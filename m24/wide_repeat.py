"""U33 replication. Independent training shuffles, same diagonal estimator."""
import json
from pathlib import Path
import sys

import numpy as np
import wide
from wide import sha

FIRST = wide.OUT
OUT = FIRST.parent/"wide_repeat"
SEED = 20261216


def read(p):
    return json.loads(p.read_text())


def source():
    m = read(Path("m24/u33.json"))
    if (m["job"]["script"]!=sha("m24/wide.py") or m["script"]!=sha("m24/wide_scores.py")
        or m["paired"]!=sha("m24/u33.npz") or m["penalty"]!=read(FIRST/"penalty.json")
        or m["penalty"]["matrix"]!=sha(FIRST/"penalty.npz")
        or m["job"]["data"]!=sha(FIRST/"wide_inputs.npz")):
        raise ValueError("first fit")
    return m


def prepare():
    m = source()
    wide.OUT = OUT
    wide.SEED = SEED
    wide.prepare()
    p = OUT/"wide_job.json"
    rec = read(p)
    if set(rec["orders"])&set(m["job"]["orders"]):
        raise ValueError("shared permutations")
    with np.load(OUT/"wide_inputs.npz") as a,np.load(FIRST/"wide_inputs.npz") as b:
        for name in ("idx","ptr","ids"):
            np.testing.assert_array_equal(a[name],b[name])
    rec.update(repeat=sha(__file__))
    p.write_text(json.dumps(rec,indent=2))


def worker():
    if read(Path("wide_job.json"))["repeat"]!=sha(__file__):
        raise ValueError("script")
    wide.SEED = SEED
    wide.worker()


def verify_frequency(model,idx):
    from role_inputs import source as load_training,training,OUT as ROLES
    texts,_ = load_training()
    rows,_,info = training()
    if info!=source()["penalty"]["source"]:
        raise ValueError("U24")
    with np.load(ROLES/"bags.npz") as f:
        keep = f["keep"]
    if len(rows)!=len(keep):
        raise ValueError("rows")
    counts = np.zeros(len(model.w),"d")
    for start in range(0,len(keep),4096):
        seq = model.tok.encode_batch_fast([texts[j] for j in keep[start:start+4096]])
        for e in seq:
            raw = e.ids[1:-1]
            if not raw:
                raise ValueError("empty")
            np.add.at(counts,raw,1/len(raw))
    return counts[idx]/counts[idx].mean()


def load(rec):
    from directions import norm
    from scipy.sparse import csr_matrix
    from safetensors.numpy import load_file
    from screen import TextEmbedding
    from rank_loss import compact_design
    from word_check import Frozen
    from word_repeat import digest
    from wide_scores import export
    model = Frozen()
    m = source()
    job = read(OUT/"wide_job.json")
    result = read(OUT/"wide_receipt.json")
    if (job["repeat"]!=sha(__file__) or job["seed"]!=SEED or result["job"]!=sha(OUT/"wide_job.json")
        or job["raw"]!=sha(OUT/"raw.npy") or job["data"]!=sha(OUT/"wide_inputs.npz")
        or any(job[k]!=v for k,v in m["job"].items() if k not in ("seed","orders","raw","data"))
        or result["out"]!=sha(OUT/"wide_out.npy") or result["prefix"]!=m["worker"]["prefix"]
        or result["agreement"]<.999 or len(set(result["shards"]))!=wide.PASSES
        or set(result["shards"])&set(m["worker"]["shards"])
        or digest(FIRST/"diagonal")!=m["artifacts"]["diagonal"]):
        raise ValueError("repeat")
    with np.load(OUT/"wide_inputs.npz") as f:
        idx = f["idx"]
    counts = verify_frequency(model,idx)
    with np.load(FIRST/"penalty.npz") as f:
        active = f["active"]
        d = np.zeros(len(idx),"f")
        d[active] = csr_matrix((f["data"],f["indices"],f["indptr"]),shape=(len(active),len(active))).diagonal()
    np.testing.assert_allclose(counts,d,rtol=.001,atol=1.e-6)
    raw = np.load(OUT/"wide_out.npy")
    raw -= np.load(OUT/"raw.npy",mmap_mode="r")
    if not np.isfinite(raw).all() or np.abs(raw.mean(0)).max()>1.e-5:
        raise ValueError("raw")
    rec.update(job=job,worker=result,script=sha(__file__),u33=sha("m24/u33.json"),artifacts={},movement={},
               frequency_max_relative=float(np.max(np.abs(d[active]/counts[active]-1))))
    raw *= np.float32(m["scale"])
    raw[active] = raw[active]/(1+d[active,None])
    import wide_scores
    wide_scores.OUT = OUT
    try:
        export("second",idx,model.w,raw,rec)
    finally:
        wide_scores.OUT = FIRST
    del raw
    paths = dict(diagonal=FIRST/"diagonal",second=OUT/"second")
    enc = {k:TextEmbedding("Qdrant/constella-zero",specific_model_path=str(p.resolve()),local_files_only=True)
           for k,p in paths.items()}
    def encode(task,texts,z):
        _,rows,x,c,delta,l = model.components(texts)
        out = dict(ends=model.finish(x,c,delta,l))
        design = compact_design(rows,len(model.w))
        used = np.unique(design.indices)
        for k,p in paths.items():
            v = np.stack(list(enc[k].query_embed(texts,batch_size=64)))
            q = load_file(p/"model.safetensors")
            r = design[:,used]@(q["embeddings"][used]*q["weights"][used,None])
            np.testing.assert_allclose(norm(r),v,atol=1.e-6)
            out[k] = model.finish(v,c,delta,np.linalg.norm(r,axis=1,keepdims=True))
        return out
    return encode


def score():
    from screen import TASKS
    from probe_scores import evaluate
    evaluate("u33_repeat",load,[(a,b) for a in ("diagonal","second") for b in ("ends","v1")]+[("second","diagonal")])
    with np.load("m24/u33.npz") as ref,np.load("m24/u33_repeat.npz") as actual:
        for task in TASKS:
            for k in ("ends","diagonal"):
                np.testing.assert_array_equal(ref[task+"_"+k],actual[task+"_"+k])


if __name__=="__main__":
    {"prepare":prepare,"worker":worker,"score":score}[sys.argv[1]]()
