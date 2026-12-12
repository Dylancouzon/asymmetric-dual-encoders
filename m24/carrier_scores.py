"""U39. Compare matched natural question substitutions with U33."""
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from scipy.sparse import csr_matrix
from carriers import OUT,sha,SEED,SIZE,PASSES
from directions import norm
from probe_scores import evaluate
from rank_loss import compact_design
from role_inputs import OUT as ROLES
from screen import TASKS,TextEmbedding
from wide_repeat import FIRST,source
from word_check import Frozen
from word_repeat import digest
import wide_scores

ARMS = ("early","late","natural")


def fit(model,rec):
    m = source()
    job = json.loads((OUT/"carrier_job.json").read_text())
    r = json.loads((OUT/"carrier_receipt.json").read_text())
    if (job["script"]!=sha("m24/carriers.py") or job["teacher"]!=sha("m7src/teacher.py")
        or job["helper"]!=sha("m24/dict_worker.py") or job["source"]!=sha("m24/u33.json")
        or job["training"]!=sha("m24/role_inputs.py") or job["data"]!=sha(OUT/"carrier_inputs.npz")
        or job["raw"]!=sha(OUT/"background.npy") or job["owners"]!=sha(OUT/"owners.npy")
        or m["penalty"]["source"]["bags"]!=sha(ROLES/"bags.npz") or r["job"]!=sha(OUT/"carrier_job.json")
        or r["out"]!=sha(OUT/"carrier_out.npy") or r["agreement"]<.999 or r["prefix"]!=m["worker"]["prefix"]
        or len(set(r["shards"]))!=PASSES or (job["size"],job["passes"],job["seed"])!=(SIZE,PASSES,SEED)
        or job["rev"]!=m["job"]["rev"] or digest(FIRST/"diagonal")!=m["artifacts"]["diagonal"]):
        raise ValueError("inputs")
    owners = np.load(OUT/"owners.npy")
    with np.load(ROLES/"bags.npz") as f:
        if len(owners)!=job["m"] or not np.isin(owners,f["keep"]).all() or np.diff(owners).min()<=0:
            raise ValueError("screening")
    with np.load(OUT/"carrier_inputs.npz") as f,np.load(FIRST/"wide_inputs.npz") as g:
        idx = f["idx"]
        for k in ("idx","ids","ptr"):
            np.testing.assert_array_equal(f[k],g[k])
    with np.load(FIRST/"penalty.npz") as f:
        active = f["active"]
        d = np.zeros(len(idx),"f")
        d[active] = csr_matrix((f["data"],f["indices"],f["indptr"]),shape=(len(active),len(active))).diagonal()
    delta = np.load(OUT/"carrier_out.npy")
    delta -= np.load(OUT/"background.npy",mmap_mode="r")
    if delta.shape!=(2,len(idx),1024) or not np.isfinite(delta).all() or np.abs(delta.mean(1)).max()>1.e-5:
        raise ValueError("update")
    a,b = delta
    rec.update(script=sha(__file__),u33=sha("m24/u33.json"),scale=m["scale"],job=job,worker=r,
               agreement=float(np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),artifacts={},movement={})
    previous = wide_scores.OUT
    wide_scores.OUT = OUT
    try:
        for k,change in zip(ARMS,(a,b,(a+b)/2),strict=True):
            update = change*np.float32(m["scale"])/(1+d[:,None])
            wide_scores.export(k,idx,model.w,update,rec)
    finally:
        wide_scores.OUT = previous


def load(rec):
    model = Frozen()
    fit(model,rec)
    paths = dict(diagonal=FIRST/"diagonal",**{k:OUT/k for k in ARMS})
    def encode(task,texts,z):
        _,rows,x,c,d,l = model.components(texts)
        out = dict(ends=model.finish(x,c,d,l))
        a = compact_design(rows,len(model.w))
        ids = np.unique(a.indices)
        design = a[:,ids]
        for k,path in paths.items():
            fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(path.resolve()),local_files_only=True)
            y = np.stack(list(fe.query_embed(texts,batch_size=64)))
            del fe
            item = load_file(path/"model.safetensors")
            raw = design@(item["embeddings"][ids]*item["weights"][ids,None])
            del item
            np.testing.assert_allclose(norm(raw),y,atol=1.e-6)
            out[k] = model.finish(y,c,d,np.linalg.norm(raw,axis=1,keepdims=True))
        return out
    return encode


if __name__=="__main__":
    evaluate("u39",load,[(a,b) for a in ARMS for b in ("v1","ends","diagonal")])
    with np.load("m24/u39.npz") as new,np.load("m24/u33.npz") as ref:
        for task in TASKS:
            for k in ("diagonal","ends"):
                np.testing.assert_array_equal(new[task+"_"+k],ref[task+"_"+k])
