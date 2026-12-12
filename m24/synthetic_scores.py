"""U44. Compare both generated halves, pooled trees and constant control on U42."""
from pathlib import Path
import numpy as np
from synthetic_rules import OUT,BASE,ARMS,LIB,library,predict,read,sha,PublicZero,normalized
from probe_scores import evaluate,TASKS


def load(rec):
    m = read(OUT/"trained.json")
    if (m["script"]!=sha("m24/synthetic_rules.py") or m["encoder"]!=sha("m24/public_encoder.py")
        or m["build"]["library"]!=sha(LIB) or m["build"]["cpp"]!=sha("m24/rules.cpp")
        or m["teacher"]["inputs"]["table"]!=sha(BASE/"table.json")
        or read(Path("m24/u42.json"))["build"]!=sha(BASE/"table.json")
        or read(Path("m24/u42.json"))["paired"]!=sha("m24/u42.npz")):
        raise ValueError("model")
    lib = library()
    trees = {}
    for name,h in m["files"].items():
        p = OUT/(name+".npy")
        if sha(p)!=h:
            raise ValueError("checksum")
        trees[name] = np.load(p)
    model = PublicZero()
    rec.update(script=sha(__file__),model=m,build=sha(OUT/"trained.json"),u42=sha("m24/u42.json"))
    def encode(task,texts,z):
        orig,x,delta = model.parts(texts)
        rows = [u[1:-1] for u in orig]
        q = normalized(x@model.w+delta)
        out = dict(public=q,offset=normalized(q+trees["offset"]))
        for name in ARMS:
            out[name] = normalized(q+predict(lib,trees[name],rows))
        return out
    return encode


if __name__=="__main__":
    evaluate("u44",load,[(a,b) for a in ["offset",*ARMS] for b in ("v1","public")]+[("grammar","offset")])
    with np.load("m24/u42.npz") as a,np.load("m24/u44.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(a[task+"_public"],b[task+"_public"])
