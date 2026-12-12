"""Exploratory exact comparisons. Write individual outcomes only to private scratch."""
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
import fastembed
import long_docs
from compare import bootstrap, DRAWS, SEED
from fastzero_test import control
from public_eval import receipt, load_task, exact, TASKS, summary
from public_words import read, save, sha
from public_encoder import normalized
from pieces import HOME, Pieces
from term_fit import run

PIN = "6af49850e422221ecebdd6c46c83de458e6442ea"


def tasks(extra):
    for task in TASKS:
        d, texts, ids, gold, meta = load_task(task)
        ref, orig, base = receipt(task)
        if orig != meta:
            raise ValueError("development data")
        np.testing.assert_array_equal(ids, base["qids"])
        np.testing.assert_array_equal([min(10,len(g)) for g in gold], base["ideal_count"])
        yield task, d, texts, ids, gold, ref, base["v1"]
    if extra:
        for task in long_docs.PINS:
            meta, _, texts, gold = long_docs.data(task)
            d, manifest = long_docs.matrix(task,meta)
            original = read(Path("m24/long_scores.json"))["tasks"][task]
            if manifest != original["manifest"]:
                raise ValueError(task)
            flags = np.frombuffer(bytes.fromhex(original["packed"]["v1"]), "u1").reshape(-1,2)
            yield task, d, texts, list(range(len(texts))), gold, meta, flags


def evaluate(tag, encode, meta, contrasts=(), extra=False):
    fe = HOME / "fastembed-main"
    if (not Path(fastembed.__file__).resolve().is_relative_to(fe.resolve())
            or subprocess.check_output(["git","-C",str(fe),"rev-parse","HEAD"],text=True).strip() != PIN
            or subprocess.check_output(["git","-C",str(fe),"status","--porcelain"])):
        raise ValueError("FastEmbed")
    out = Path("m27") / (tag+".json")
    private = HOME / (tag+".npz")
    if out.exists() or private.exists():
        raise FileExistsError(tag)
    baseline = control(False)
    rng = np.random.default_rng(SEED)
    rec = dict(label="Exploratory exact development only. Pointwise intervals.",
               pin=PIN, code=sha(__file__), numpy=np.__version__, seed=SEED, draws=DRAWS,
               meta=meta, tasks={})
    means, boots, pairs = [], [], {}
    for task,d,texts,ids,gold,ref,expected in tasks(extra):
        z = np.stack(list(baseline.query_embed(texts,batch_size=64)))
        q = encode(texts, z)
        if "v1" in q or not q:
            raise ValueError("arms")
        if not means:
            keys = list(q)
            cs = [(k,"v1") for k in keys] + list(contrasts)
        if list(q) != keys:
            raise ValueError("missing arm")
        scores, hashes = {}, {}
        for arm, x in dict(v1=z, **q).items():
            if x.dtype != np.float32:
                raise ValueError(arm)
            hits, scores[arm] = exact(x,d,gold)
            hashes[arm] = hashlib.sha256(x.tobytes()).hexdigest()
            packed = np.packbits(hits,axis=1)
            if arm == "v1":
                np.testing.assert_array_equal(packed,expected)
            pairs[task+"_"+arm] = packed
        pairs[task+"_ideal"] = np.array([min(10,len(g)) for g in gold],"u1")
        delta = np.column_stack([scores[a]-scores[b] for a,b in cs])
        n, draws = bootstrap(task,ids,delta,rng)
        means.append(delta.mean(0))
        boots.append(draws)
        rec["tasks"][task] = dict(ref=ref,n=len(ids),groups=n,outputs=hashes,
                                  ndcg={k:float(v.mean()) for k,v in scores.items()},
                                  changes=summary([means[-1]],[draws],cs))
        print(task, dict(zip(keys,means[-1][:len(keys)].round(6).tolist())))
    rec["four"] = summary(means[:4],boots[:4],cs)
    if extra:
        rec["long"] = summary(means[4:],boots[4:],cs)
    with private.open("xb") as f:
        np.savez_compressed(f,**pairs)
    rec["private"] = sha(private)
    save(out,rec)
    print(rec["four"])


def predictor(names):
    model = Pieces().setup()
    trees, meta = {}, {}
    for name in names:
        path = HOME / f"pieces_{name}.npz"
        r = meta[name] = read(path.with_suffix(".json"))
        if r["model"] != sha(path) or r["script"] != sha("m27/pieces.py"):
            raise ValueError("model")
        with np.load(path) as f:
            trees[name] = [(f[f"nodes{k}"],float(f[f"bias{k}"])) for k in range(2)]

    def encode(texts, z):
        out = {k:z.copy() for k in names}
        if "full" in names:
            out.update(lex=z.copy(), iso=z.copy())
        for start in range(0,len(z),1024):
            rows = [e.ids for e in model.tok.encode_batch_fast(texts[start:start+1024])]
            obs = list(model.batch(rows))
            if not obs:
                continue
            x = np.vstack([v[1] for v in obs])
            for key, tree in trees.items():
                left,right = [run(x,*a).astype("f") for a in tree]
                offset = 0
                for i,_,a,b,_ in obs:
                    sl = slice(offset,offset+len(a))
                    offset += len(a)
                    u,v = left[sl]@a,right[sl]@b
                    j = start+i
                    out[key][j] = normalized(z[j]+u+v)
                    if key == "full":
                        out["lex"][j] = normalized(z[j]+u)
                        out["iso"][j] = normalized(z[j]+v)
        return out
    return encode,meta


if __name__ == "__main__":
    if sys.argv[1] == "r1":
        evaluate("r1",*predictor(["full"]),[("full","lex"),("full","iso")],extra=True)
    elif sys.argv[1] == "repeat":
        evaluate("repeat",*predictor(["even","odd"]),extra=True)
    else:
        raise ValueError("unknown screen")
