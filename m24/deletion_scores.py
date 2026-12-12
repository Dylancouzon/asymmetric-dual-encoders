"""U46. Direct comparison of marginal updates with the U43 table and v1."""
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from public_encoder import PublicZero,normalized
from public_eval import evaluate,TASKS
from deletion_fit import ARMS,OUT,PARENT,sha,read


def load(rec):
    model = PublicZero()
    m = read(OUT/"models.json")
    parent = read(Path("m24/u43.json"))
    if (parent["build"]!=sha(PARENT/"models.json") or parent["paired"]!=sha("m24/u43.npz")
        or m["script"]!=sha("m24/deletion_fit.py") or m["job"]["parent"]!=parent["build"]
        or m["job"]["helper"]!=sha("m24/public_encoder.py")
        or parent["models"]["files"]["weighted"]["sha"]!=sha(PARENT/"weighted.safetensors")):
        raise ValueError("versions")
    rec.update(script=sha(__file__),models=m,u43=sha("m24/u43.json"),build=sha(OUT/"models.json"))
    paths = {"weighted":PARENT/"weighted.safetensors"}
    for name in ARMS:
        paths[name] = OUT/(name+".safetensors")
        if sha(paths[name])!=m["files"][name]["sha"]:
            raise ValueError("weights")
    def encode(task,texts,z):
        _,x,delta = model.parts(texts)
        ids = np.unique(x.indices)
        u = x[:,ids]
        out = {}
        for name,p in paths.items():
            w = load_file(p)
            rows = w["embeddings"][ids]*w["weights"][ids,None]
            raw = u@rows
            for i in np.linspace(0,len(texts)-1,16,dtype=int):
                k = x.indices[x.indptr[i]:x.indptr[i+1]]
                v = x.data[x.indptr[i]:x.indptr[i+1]].astype("d")
                np.testing.assert_allclose(raw[i],(v*w["weights"][k])@w["embeddings"][k],atol=6.e-6)
            out[name] = normalized(raw+delta)
            del w
        return out
    return encode


if __name__=="__main__":
    evaluate("u46",load,[(a,b) for a in ARMS for b in ("weighted","v1")]+[("orthogonal","paired")])
    with np.load("m24/u43.npz") as a,np.load("m24/u46.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(a[task+"_weighted"],b[task+"_weighted"])
