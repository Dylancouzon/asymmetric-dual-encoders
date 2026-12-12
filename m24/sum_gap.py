"""D27. Privileged decomposition on the uncompressed development reference only."""
import hashlib
from pathlib import Path
import numpy as np
from active_basis import project
from prepare import get_vectors
from term_scores import models,Features,representations,run
from public_eval import evaluate,normalized,TASKS,read,sha

PATH = Path("m24")
ARMS = ("scale","direction","joint")


def split(heads,diff):
    weights,_,rank,_ = np.linalg.lstsq(heads.T,diff,rcond=1.e-10)
    inside = weights@heads
    outside = diff-inside
    np.testing.assert_allclose(heads@outside,0.,atol=1.e-9,rtol=0)
    np.testing.assert_allclose(inside@inside+outside@outside,diff@diff,atol=1.e-9,rtol=0)
    return inside,outside,int(rank)


def load(rec):
    old = {k:read(PATH/(k+".json")) for k in ("u56","d17")}
    for k,v in old.items():
        if v["paired"]!=sha(PATH/(k+".npz")):
            raise ValueError(k)
    original = {}
    trees = models(original)["full"]
    if (any(original[k]!=old["u56"][k] for k in original)
        or sha(PATH/"active_basis.py")!=old["d17"]["script"]):
        raise ValueError("parent")
    f = Features()
    rec.update(script=sha(__file__),references={k:sha(PATH/(k+".json")) for k in old},
               diagnostic="Privileged per-query projections using full teacher. Development only.",geometry={})
    def encode(task,texts,z):
        t,meta = get_vectors("query_"+task)
        if (meta["sha256"]!=old["d17"]["teachers"][task]
            or meta["query_order"]!=hashlib.sha256(b"".join(s.encode()+b"\0" for s in texts)).hexdigest()):
            raise ValueError("Stella")
        raw = [e.ids for e in f.f.model.tok.encode_batch_fast(texts)]
        p,rows = representations(f.f,raw)
        out = {k:np.empty_like(p) for k in ("full",*ARMS)}
        geometry = []
        for start in range(0,len(rows),2048):
            obs = [f.one(r,v) for r,v in zip(rows[start:start+2048],p[start:start+2048],strict=True)]
            ptr = np.cumsum([0]+[len(a) for a,_,_ in obs])
            x = np.vstack([a for a,_,_ in obs])
            left,right = [run(x,*a).astype("f") for a in trees]
            for j,(_,a,b) in enumerate(obs):
                i = j+start
                sl = slice(ptr[j],ptr[j+1])
                u,v = left[sl]@a,right[sl]@b
                out["full"][i] = normalized(p[i]+u+v)
                heads = np.stack([u,v]).astype("d")
                pred = heads.sum(axis=0)
                d = project(np.vstack([a,b]),t[i].astype("d")-p[i],.25,i%257==0)
                h,r,rank = split(heads,d-pred)
                np.testing.assert_allclose(pred+h+r,d,atol=1.e-10,rtol=0)
                geometry.append((rank,h@h,r@r))
                for k,q in zip(ARMS,(pred+h,pred+r,d),strict=True):
                    out[k][i] = normalized(p[i]+q)
        ranks,y,w = np.asarray(geometry).T
        rec["geometry"][task] = dict(n=len(ranks),rank_two=int((ranks==2).sum()),
            inside_sq=float(y.sum()),outside_sq=float(w.sum()),inside_share=float(y.sum()/(y+w).sum()))
        return out
    return encode


def parents():
    with np.load(PATH/"d27.npz") as x:
        for tag,k in (("u56","full"),("d17","joint")):
            with np.load(PATH/(tag+".npz")) as ref:
                for task in TASKS:
                    np.testing.assert_array_equal(x[task+"_"+k],ref[task+"_"+k])
    print("Both parents matched",read(PATH/"d27.json")["geometry"])


if __name__=="__main__":
    import sys
    if sys.argv[1:]!=["check"]:
        evaluate("d27",load,[(k,"full") for k in ARMS]+[("direction","scale"),("joint","direction"),("joint","scale")])
    parents()
