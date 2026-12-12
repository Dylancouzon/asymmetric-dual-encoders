"""U43. Paired evaluation against the pinned U42 table."""
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from public_encoder import PublicZero,normalized
from quad_table import ARMS,sha,read,OUT,TABLE
from probe_scores import evaluate,TASKS


def load(rec):
    model = PublicZero()
    m = read(OUT/"models.json")
    if (m["script"]!=sha("m24/quad_table.py") or m["job"]["encoder"]!=sha("m24/public_encoder.py")
        or m["job"]["table"]!=sha(TABLE/"table.json") or m["quant"]!=sha("m24/public_table.py")
        or read(Path("m24/u42.json"))["build"]!=m["job"]["table"]
        or read(Path("m24/u42.json"))["paired"]!=sha("m24/u42.npz")):
        raise ValueError("versions")
    rec.update(script=sha(__file__),models=m,build=sha(OUT/"models.json"),u42=sha("m24/u42.json"))
    for name in ARMS:
        if sha(OUT/(name+".safetensors"))!=m["files"][name]["sha"]:
            raise ValueError("table")
    def encode(task,texts,z):
        _,x,delta = model.parts(texts)
        ids = np.unique(x.indices)
        u = x[:,ids]
        out = {"public":normalized(x@model.w+delta)}
        for name in ARMS:
            w = load_file(OUT/(name+".safetensors"))
            raw = u@(w["embeddings"][ids]*w["weights"][ids,None])
            for i in np.linspace(0,len(texts)-1,32,dtype=int):
                k = x.indices[x.indptr[i]:x.indptr[i+1]]
                v = x.data[x.indptr[i]:x.indptr[i+1]].astype("d")
                check = (v*w["weights"][k])@w["embeddings"][k]
                np.testing.assert_allclose(raw[i],check,atol=6.e-6)
            del w
            out[name] = normalized(raw+delta)
        return out
    return encode


if __name__=="__main__":
    evaluate("u43",load,[(a,b) for a in ARMS for b in ("v1","public")]+
             [("weighted",k) for k in ("expanded","unprotected")])
    with np.load("m24/u42.npz") as a,np.load("m24/u43.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(a[task+"_public"],b[task+"_public"])
