"""U33. Compare the unconstrained update with two natural-query penalties."""
import json
from pathlib import Path
import shutil
import time
import numpy as np
from scipy.sparse import csr_matrix
from safetensors.numpy import load_file,save_file

from control_repeat import OUT as CONTROL
from directions import norm
from prepare import REV
from probe_scores import evaluate
from rank_loss import compact_design
from screen import TASKS,TextEmbedding
from unseen import UNION
from wide import OUT,PASSES,SEED,sha
from wide_penalty import solve
from word_check import Frozen
from word_repeat import digest

ARMS = ("wide","diagonal","preserve")


def read(p):
    return json.loads(Path(p).read_text())


def inputs(rec):
    ref = read("m24/u28.json")
    u32 = read("m24/u32.json")
    job = read(OUT/"wide_job.json")
    result = read(OUT/"wide_receipt.json")
    penalty = read(OUT/"penalty.json")
    if (job["script"]!=sha("m24/wide.py") or job["helper"]!=sha("m24/dict_worker.py")
        or job["teacher"]!=sha("m7src/teacher.py") or job["rev"]!=REV
        or job["u16"]!=sha("m24/u16.json") or job["data"]!=sha(OUT/"wide_inputs.npz")
        or job["raw"]!=sha(OUT/"raw.npy") or (job["passes"],job["seed"])!=(PASSES,SEED)
        or result["job"]!=sha(OUT/"wide_job.json") or result["out"]!=sha(OUT/"wide_out.npy")
        or result["prefix"]!=ref["worker"]["prefix"] or len(set(result["shards"]))!=PASSES
        or result["agreement"]<.999 or penalty["input"]!=job["data"]
        or penalty["matrix"]!=sha(OUT/"penalty.npz") or penalty["u24"]!=sha("m24/u24.json")
        or penalty["script"]!=sha("m24/wide_penalty.py")
        or u32["u28"]!=sha("m24/u28.json") or u32["paired"]!=sha("m24/u32.npz")
        or u32["u30"]!=sha("m24/u30.json") or u32["composition"]!=sha("m24/word_check.py")
        or u32["artifacts"]["combination"]!=digest(CONTROL/"combination")):
        raise ValueError("provenance")
    with np.load(OUT/"wide_inputs.npz") as f:
        idx = f["idx"]
    with np.load(OUT/"penalty.npz") as f:
        active = f["active"]
        g = csr_matrix((f["data"],f["indices"],f["indptr"]),shape=(len(active),len(active)))
    np.testing.assert_allclose(g.diagonal().sum(dtype="d"),len(idx),rtol=1.e-6)
    raw = np.load(OUT/"wide_out.npy")
    raw -= np.load(OUT/"raw.npy",mmap_mode="r")
    if (raw.shape!=(len(idx),1024) or len(idx)!=job["n"] or not np.isfinite(raw).all()
        or np.diff(idx).min()<1 or np.diff(active).min()<1 or np.abs(raw.mean(0)).max()>1.e-5):
        raise ValueError("raw update")
    scale = float(ref["movement"]["full"]["scale"])
    rec.update(script=sha(__file__),job=job,worker=result,penalty=penalty,u32=sha("m24/u32.json"),
               scale=scale,artifacts={},movement={})
    raw *= np.float32(scale)
    return idx,raw,active,g


def export(k,idx,w,change,rec):
    path = OUT/k
    path.mkdir(exist_ok=False)
    item = load_file(UNION/"model.safetensors")
    rows = w[idx]+change
    scales = np.maximum(np.max(np.abs(rows),axis=1),1.e-9)/127
    item["embeddings"][idx] = np.rint(rows/scales[:,None]).clip(-127,127).astype("i1")
    item["weights"][idx] = scales
    rec["movement"][k] = float(np.linalg.norm(change)/np.linalg.norm(w[idx]))
    shutil.copyfile(UNION/"tokenizer.json",path/"tokenizer.json")
    save_file(item,str(path/"model.safetensors"))
    rec["artifacts"][k] = digest(path)


def fit(w,rec):
    idx,change,active,g = inputs(rec)
    export("wide",idx,w,change,rec)
    b = change[active]
    change[active] = b/(1+g.diagonal()[:,None])
    export("diagonal",idx,w,change,rec)
    change[active],rec["solver"] = solve(g,b)
    export("preserve",idx,w,change,rec)


def load(rec):
    start = time.monotonic()
    frozen = Frozen()
    fit(frozen.w,rec)
    print("fit",rec["solver"],time.monotonic()-start,flush=True)
    paths = dict(with_fallback=CONTROL/"combination",**{k:OUT/k for k in ARMS})
    enc = {k:TextEmbedding("Qdrant/constella-zero",specific_model_path=str(p.resolve()),local_files_only=True)
           for k,p in paths.items()}
    def encode(task,texts,z):
        _,rows,x,c,d,l = frozen.components(texts)
        design = compact_design(rows,len(frozen.w))
        out = dict(ends=frozen.finish(x,c,d,l))
        for k,model in enc.items():
            y = np.stack(list(model.query_embed(texts,batch_size=64)))
            item = load_file(paths[k]/"model.safetensors")
            active = np.unique(design.indices)
            raw = design[:,active]@(item["embeddings"][active]*item["weights"][active,None])
            np.testing.assert_allclose(norm(raw),y,atol=1.e-6)
            out[k] = frozen.finish(y,c,d,np.linalg.norm(raw,axis=1,keepdims=True))
        return out
    return encode


if __name__=="__main__":
    evaluate("u33",load,[(a,b) for a in ARMS for b in ("ends","with_fallback","v1")]+
             [("diagonal","wide"),("preserve","wide"),("preserve","diagonal")])
    with np.load("m24/u32.npz") as ref,np.load("m24/u33.npz") as result:
        for task in TASKS:
            for k in ("ends","with_fallback"):
                np.testing.assert_array_equal(ref[task+"_"+k],result[task+"_"+k])
