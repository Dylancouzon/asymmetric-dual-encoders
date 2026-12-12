"""U54. Test the five frozen corrections with U48 minus generated derivatives."""
from pathlib import Path
import numpy as np
from natural_fit import ARMS,OUT,Forms,normalized,representations,flatten,predict,interpret,ROOT,dependencies
from natural_input import sha,read,inputs
from public_eval import evaluate,TASKS


def checks(f):
    meta = read(OUT/"fit.json")
    if (meta["scripts"]!=dependencies() or meta["job"]!=inputs()[0] or meta["forms"]!=f.fit
        or meta["probe"]!=read(OUT/"probe.json") or meta["lib"]!=sha(ROOT/"rules.dylib")
        or meta["parent"]!=sha(ROOT/"quad/weighted.safetensors") or meta["table"]!=f.model.meta["table"]
        or any(meta["files"][k]["sha"]!=sha(OUT/(k+".npy")) for k in ARMS)):
        raise ValueError("model")
    return meta


def load(rec):
    f = Forms()
    rec.update(fit=checks(f),script=sha(__file__),baseline=sha("m24/u52.json"))
    models = {k:np.load(OUT/(k+".npy")) for k in ARMS}
    def encode(task,texts,z):
        raw = [e.ids for e in f.model.tok.encode_batch_fast(texts)]
        p,_ = representations(f,raw)
        out = {"trim":p}
        args = flatten(raw)
        for k,m in models.items():
            c = predict(m,*args)
            for j in (0,len(raw)-1):
                np.testing.assert_allclose(c[j],interpret(m,raw[j]),atol=1.e-6)
            out[k] = normalized(p+c)
        return out
    return encode


if __name__=="__main__":
    evaluate("u54",load,[(k,b) for k in ARMS for b in ("trim","v1")]+
        [("full","original"),("outside","full")])
    if sha("m24/u52.npz")!=read(Path("m24/u52.json"))["paired"]:
        raise ValueError("baseline")
    with np.load("m24/u52.npz") as a,np.load("m24/u54.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(a[task+"_trim"],b[task+"_trim"])
