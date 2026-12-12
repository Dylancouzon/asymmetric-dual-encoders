"""Shared exact evaluation of frozen numerical query transforms."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from compare import SEED, DRAWS, bootstrap
from directions import norm
from order_probe import OUT
from prepare import get_vectors,sha
from rule_scores import models
from rules import flatten,predict
from screen import exact,load_task,static,TASKS
from studio_input import PACK


def load_transport(rec):
    rec["worker"] = job = json.loads((PACK/"transport.json").read_text())
    info = json.loads((PACK/"local.json").read_text())
    if (job["script"]!=sha("m24/transport.py") or job["output"]!=sha(PACK/"transport.npz")
        or job["inputs"]!=sha(PACK/"inputs.npz") or job["inputs"]!=info["data"]
        or info["script"]!=sha("m24/studio_input.py") or info["inputs"]!=rec["training"]):
        raise ValueError("inputs")
    with np.load(PACK/"transport.npz") as f:
        x,y,a,b = (f[k] for k in ("x","y","a","b"))
    if x.shape!=(1024,129) or y.shape!=x.shape or not (np.diff(x,axis=1)>0).all():
        raise ValueError("knots")
    def encode(task,texts,z):
        v = np.column_stack([np.interp(q,s,t) for q,s,t in zip(z.T,x,y,strict=True)])
        return dict(affine=norm(z*a+b),quantile=norm(v.astype("f")))
    return encode


def load_order(rec):
    rec["probe"] = info = json.loads((OUT/"meta.json").read_text())
    if info["script"]!=sha("m24/order_probe.py") or info["teacher"]!=sha("m7src/teacher.py"):
        raise ValueError("probe")
    def encode(task,texts,z):
        docs,meta = get_vectors("query_"+task)
        stats = info["tasks"][task]
        if (hashlib.sha256(b"".join(s.encode()+b"\x00" for s in texts)).hexdigest()!=meta["query_order"] or
            stats["teacher"]!=meta["sha256"] or info["prefix"]!=meta["prefix"]):
            raise ValueError("teacher")
        out = dict(stella=docs)
        for arm,digest in stats["files"].items():
            p = OUT/(task+"_"+arm+".npy")
            if sha(p)!=digest:
                raise ValueError("cache")
            out[arm] = np.load(p)
        return out
    return encode


def evaluate(tag,loader,contrasts):
    dest = Path("m24")/(tag+".json")
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    original,trees,fe,tok = models()
    u7 = json.loads(Path("m24/u7.json").read_text())
    if original!=u7["training"] or sha("m24/u7.npz")!=u7["paired"]:
        raise ValueError("U7")
    scripts = "probe_scores directions overlap rules rule_scores compare screen universal blocks prepare forums"
    rec = dict(label="Exploratory. Pointwise intervals. No release test.",seed=SEED,draws=DRAWS,
               scripts={n:sha(f"m24/{n}.py") for n in scripts.split()},numpy=np.__version__,
               u7=sha("m24/u7.json"),fastembed=sha(static.__file__),training=original["inputs"],tasks={})
    encode = loader(rec)
    pairs,points,boots = {},[],[]
    rng = np.random.default_rng(SEED)
    for task in TASKS:
        d,texts,ids,gold,meta = load_task(task)
        bags = [e.ids for e in tok.encode_batch_fast(texts)]
        z = np.stack(list(fe.query_embed(texts,batch_size=64)))
        queries = dict(v1=z,u7=norm(z+predict(trees["correction"],*flatten(bags))))
        queries.update(encode(task,texts,z))
        half = "source" if task in ("squad","esci") else "forums"
        ref = Path(f"m24/u1_{half}.json")
        orig = json.loads(ref.read_text())
        if (orig["paired_sha256"]!=sha(ref.with_suffix(".npz")) or orig["fastembed_static"]!=rec["fastembed"]
            or orig["tasks"][task]["inputs"]!=meta):
            raise ValueError("baseline inputs")
        scores = {}
        with np.load(ref.with_suffix(".npz")) as baseline,np.load("m24/u7.npz") as control:
            for k,v in [("qids",ids),("ideal_count",[min(10,len(g)) for g in gold])]:
                np.testing.assert_array_equal(v,baseline[task+"_"+k])
            for name,v in queries.items():
                if v.dtype!=np.float32:
                    raise ValueError("dtype")
                hits,scores[name] = exact(v,d,gold)
                packed = np.packbits(hits,axis=1)
                if name=="v1":
                    np.testing.assert_array_equal(packed,baseline[task+"_v1"])
                elif name=="u7":
                    np.testing.assert_array_equal(packed,control[task+"_correction"])
                else:
                    pairs[task+"_"+name] = packed
        change = np.column_stack([scores[a]-scores[b] for a,b in contrasts])
        points.append(change.mean(0))
        n,boot = bootstrap(task,ids,change,rng)
        boots.append(boot)
        rec["tasks"][task] = dict(ref=sha(ref),groups=n,ndcg={a:float(v.mean()) for a,v in scores.items()})
        print(task,rec["tasks"][task],flush=True)
    ci = np.percentile(np.mean(boots,axis=0),[2.5,97.5],axis=0)
    rec["changes"] = {a+" minus "+b:[v,*ci[:,i]]
                      for i,((a,b),v) in enumerate(zip(contrasts,np.mean(points,axis=0)))}
    with dest.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,**pairs)
    rec["paired"] = sha(dest.with_suffix(".npz"))
    with dest.open("x") as f:
        json.dump(rec,f,indent=2,allow_nan=False)
    print(json.dumps(rec["changes"]))


if __name__=="__main__":
    for tag in sys.argv[1:]:
        if tag=="d5":
            evaluate(tag,load_order,[("stella","v1"),("bag","v1"),("words","v1"),("bag","stella"),
                                    ("words","stella"),("words","bag")])
        elif tag=="u13":
            evaluate(tag,load_transport,[(a,b) for a in ("affine","quantile") for b in ("v1","u7")])
        else:
            raise ValueError(tag)
