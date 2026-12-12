"""U21. Compile paired deletion effects into the fixed compact vocabulary."""
import json
from pathlib import Path
import shutil
import numpy as np
from safetensors.numpy import load_file,save_file

from directions import norm
from omit_input import OUT,PARENT
from probe_scores import evaluate
from rule_scores import models
from rules import flatten,predict
from screen import TextEmbedding,TASKS
from universal import sha
from word_repeat import digest


def load(rec):
    m = json.loads((OUT/"local.json").read_text())
    r = json.loads((OUT/"omit_receipt.json").read_text())
    if (m["inputs"]!=sha(OUT/"omit.json") or m["compact"]!=sha(OUT/"compact.json")
        or m["parent"]!=sha("m24/u19.json") or m["script"]!=sha("m24/omit_input.py")
        or r["input"]!=sha(OUT/"local.json") or m["worker"]!=sha("m24/omit_worker.py")
        or r["output"]!=sha(OUT/"omit_out.npz") or r["n"]!=m["n"]+m["edits"]
        or digest(PARENT)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]):
        raise ValueError("inputs")
    rec.update(script=sha(__file__),sample=m,worker=r,prior=32)
    q = load_file(PARENT/"model.safetensors")
    w = q["embeddings"]*q["weights"][:,None]
    count = np.zeros(30522,int)
    sums = np.zeros((30522,1024),"f")
    groups = json.loads((OUT/"omit.json").read_text())
    compact = json.loads((OUT/"compact.json").read_text())
    for (ids,pos,length),row in zip(groups,compact,strict=True):
        idx,c = np.unique(row,return_counts=True)
        raw = np.sqrt(c.astype("f"))@w[idx]
        if abs(float(np.linalg.norm(raw))-length)>1.e-5:
            raise ValueError("length")
        for j in pos:
            k = ids[j]
            if row.count(k)!=1 or ids.count(k)!=1:
                raise ValueError("not unique")
            sums[k]+=raw-length*norm(raw-w[k])
            count[k]+=1
    with np.load(OUT/"omit_out.npz") as data:
        keys = data["keys"]
        np.testing.assert_array_equal(keys,np.flatnonzero(count))
        np.testing.assert_array_equal(count[keys],data["count"])
        delta = (data["sums"]-sums[keys])/(count[keys,None]+32)
    out = OUT/"model"
    out.mkdir(exist_ok=False)
    rows = w[keys]+delta
    if not np.isfinite(rows).all():
        raise ValueError("update")
    scale = np.maximum(np.abs(rows).max(1),1.e-9)/127
    q["weights"][keys] = scale
    q["embeddings"][keys] = np.rint(rows/scale[:,None]).clip(-127,127).astype("i1")
    save_file(q,str(out/"model.safetensors"))
    shutil.copyfile(PARENT/"tokenizer.json",out/"tokenizer.json")
    rec.update(bundle=digest(out),n=len(keys))
    enc = {n:TextEmbedding("Qdrant/constella-zero",specific_model_path=str(p.resolve()),local_files_only=True)
           for n,p in [("wp64",PARENT),("omit",out)]}
    _,trees,_,tok = models()
    def encode(task,texts,z):
        v = {n:np.stack(list(e.query_embed(texts,batch_size=64))) for n,e in enc.items()}
        c = predict(trees["correction"],*flatten([e.ids for e in tok.encode_batch_fast(texts)]))
        for name in enc:
            v[name+"_rules"] = norm(v[name]+c)
        return v
    return encode


if __name__=="__main__":
    evaluate("u21",load,[("omit","v1"),("omit","wp64"),("omit_rules","v1"),("omit_rules","wp64_rules")])
    with np.load("m24/u21.npz") as new,np.load("m24/compact_rule.npz") as ref:
        for task in TASKS:
            for arm in ("wp64","wp64_rules"):
                np.testing.assert_array_equal(new[task+"_"+arm],ref[task+"_"+arm])
