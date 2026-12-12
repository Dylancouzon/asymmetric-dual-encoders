"""D12 diagnostic only. Never use development probes as model parameters."""
import json
from pathlib import Path
import numpy as np
from edge_effects import OUT as EDGES
import representative
from probe_scores import evaluate
from reliable_rows import OUT
from screen import TASKS
from title_repeat import Titles,sha,digest
from public_encoder import PublicZero,normalized
from public_words import OUT as PUBLIC,read

PARENTS = ("joint","public")


def load(rec):
    refs = {name:read(Path("m24")/(name+".json")) for name in ("d10","u41","u38","u42_replay")}
    r = refs["d10"]
    path = OUT/"signal_both"
    if (r["interpolation"]!=read(representative.OUT/"meta.json") or r["probe"]!=read(EDGES/"meta.json")
        or r["interpolation"]["script"]!=sha("m24/representative.py")
        or digest(path)!=refs["u38"]["artifacts"]["signal_both"]
        or refs["u41"]["u38"]!=sha("m24/u38.json") or refs["u42_replay"]["build"]!=sha(PUBLIC/"table.json")
        or any(m["paired"]!=sha("m24/"+k+".npz") for k,m in refs.items())):
        raise ValueError("inputs")
    rec.update(script=sha(__file__),label="Development-only diagnostic. No fitting or candidate.",
               helpers={k:sha("m24/"+k+".py") for k in ("public_encoder","title_repeat","representative","edge_effects")},
               references={k:sha("m24/"+k+".json") for k in refs})
    model = Titles()
    public = PublicZero()
    def encode(task,texts,z):
        a,b = EDGES/(task+".npy"),representative.OUT/(task+".npy")
        if sha(a)!=r["probe"]["tasks"][task]["sha"] or sha(b)!=r["interpolation"]["tasks"][task]["sha"]:
            raise ValueError("probes")
        exact = np.load(a)[0]
        approx = np.load(b)[representative.ARMS.index("cross")]
        out = dict(joint=model.batch(texts)(path)[1],public=public.encode(texts))
        for name in PARENTS:
            out[name+"_exact"] = normalized(out[name]+exact)
            out[name+"_approx"] = normalized(out[name]+approx)
        return out
    return encode


if __name__=="__main__":
    evaluate("d12",load,[(p+k,b) for p in PARENTS for k in ("_exact","_approx") for b in ("v1",p)]+
             [(p+"_approx",p+"_exact") for p in PARENTS])
    with np.load("m24/d12.npz") as new,np.load("m24/u41.npz") as a,np.load("m24/u42_replay.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(new[task+"_joint"],a[task+"_signal_both_title"])
            np.testing.assert_array_equal(new[task+"_public"],b[task+"_public"])
