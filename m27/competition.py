"""R3 attribution, independent eigensolve and R7 measured transfer."""
from pathlib import Path

import numpy as np
from dev import evaluate, sha, read, normalized, HOME, TASKS
from public_words import tokenizer, BASE, N
from public_encoder import weights
from natural_input import inputs
from generalize import frozen, variant


def solve(g):
    x, v = np.linalg.eigh(g.astype("d"))
    return (v @ ((v.sum(0)*3)/(x+2))).astype("f")


def compare():
    w = weights(BASE/"model.safetensors")
    unit = normalized(w)
    tok = tokenizer()
    job, rows = inputs()
    counts = np.bincount(np.concatenate([r[1:-1] for r in rows]),minlength=N)
    direction = normalized(counts.astype("f") @ unit)
    del rows
    parent = variant(frozen(),disable_words=True)
    pw = parent.arrays["table"]*parent.arrays["weight"][:,None]
    pu = normalized(pw)
    meta = dict(script=sha(__file__),training=job["data"],parent=sha("m24/generalize.json"),
                panels=[])
    def encode(texts,z):
        out = {k:z.copy() for k in ("one","replay","axis","removed","single","fallback","shared","joint")}
        info = dict(eligible=0,clipped=0,max_abs_one=0.,piece_conflicts=0)
        for j,(s,e) in enumerate(zip(texts,tok.encode_batch_fast(texts),strict=True)):
            shared, ids, _, _, base = parent.encode(s,True)
            if ids!=e.ids:
                raise ValueError("dedicated word")
            out["shared"][j],out["fallback"][j],out["joint"][j] = shared,base,base
            k,c = np.unique(ids[1:-1],return_counts=True)
            if not 1<=len(k)<=32:
                continue
            info["eligible"]+=1
            if 101 in k or 102 in k:
                info["piece_conflicts"]+=1
            mult = np.sqrt(c.astype("f"))[:,None]
            v = w[k]*mult
            raw = w[101]+w[102]+v.sum(0)
            out["one"][j] = normalized(raw)
            u = unit[k]
            g = u@u.T
            axis = np.outer(u@direction,u@direction)
            removed = g-axis
            np.fill_diagonal(removed,1.)
            np.fill_diagonal(axis,1.)
            coeff = solve(g)
            info["clipped"] += int(np.any(coeff<0))
            for name,b in (("replay",coeff),("axis",solve(axis)),("removed",solve(removed)),
                           ("single",1-(g.sum(1)-1)/3)):
                out[name][j] = normalized(raw+(b.clip(0)-1)@v)
            adj = pw[k]*mult
            norm = np.linalg.norm(pw[101]+pw[102]+adj.sum(0))
            out["joint"][j] = normalized(base+((solve(pu[k]@pu[k].T).clip(0)-1)@adj)/norm)
        info["max_abs_one"] = float(abs(out["one"]-z).max())
        meta["panels"].append(info)
        return out
    evaluate("competition",encode,meta,
             [("replay","axis"),("replay","removed"),("single","replay"),
              ("joint","fallback"),("joint","shared")],extra=True)


def verify():
    from public_words import save
    from long_docs import PINS
    panels = {}
    for name in ("competition","context"):
        if read(Path("m27",name+".json"))["private"]!=sha(HOME/(name+".npz")):
            raise ValueError(name)
    if read(Path("m24/generalize.json"))["paired"]!=sha("m24/generalize.npz"):
        raise ValueError("G1")
    with (np.load(HOME/"competition.npz") as new, np.load(HOME/"context.npz") as old,
          np.load("m24/generalize.npz") as g):
        for task in (*TASKS,*PINS):
            def changed(x,y):
                return int(np.any(x!=y,axis=1).sum())
            p = task+"_"
            v = new[p+"v1"]
            rec = dict(reconstruction=changed(v,new[p+"one"]),
                       eigensolve=changed(old[p+"equal"],new[p+"replay"]),
                       changed_relevance=changed(v,new[p+"replay"]))
            if task in TASKS:
                for name in ("fallback","shared"):
                    np.testing.assert_array_equal(new[p+name],g[p+name])
            panels[task] = rec
            print(task,rec)
    save(Path("m27/competition_check.json"),dict(script=sha(__file__),panels=panels))


if __name__ == "__main__":
    compare()
    verify()
