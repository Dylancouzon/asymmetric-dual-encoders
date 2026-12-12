"""U41. Test the same title extension on both attenuation estimates and their mean."""
import json
from pathlib import Path
import numpy as np

from probe_scores import evaluate
from reliable_rows import OUT,ARMS
from screen import TASKS
from title_repeat import Titles,FIRST,sha,digest
MODELS = (*ARMS,"mean")


def load(rec):
    base = json.loads(Path("m24/u38.json").read_text())
    title = json.loads(Path("m24/u37_repeat.json").read_text())
    first = json.loads(Path("m24/u33.json").read_text())
    if (base["paired"]!=sha("m24/u38.npz") or title["paired"]!=sha("m24/u37_repeat.npz")
        or title["script"]!=sha("m24/title_repeat.py") or base["script"]!=sha("m24/reliable_rows.py")
        or base["repeat"]!=title["repeat"] or digest(FIRST/"diagonal")!=first["artifacts"]["diagonal"]
        or any(digest(OUT/k)!=base["artifacts"][k] for k in MODELS)):
        raise ValueError("parents")
    model = Titles()
    rec.update(script=sha(__file__),u38=sha("m24/u38.json"),u37_repeat=sha("m24/u37_repeat.json"))
    def encode(task,texts,z):
        apply = model.batch(texts)
        out = {}
        out["diagonal"],out["diagonal_title"] = apply(FIRST/"diagonal")
        for k in MODELS:
            out[k],out[k+"_title"] = apply(OUT/k)
        return out
    return encode


if __name__=="__main__":
    evaluate("u41",load,[(a+"_title",b) for a in MODELS for b in (a,"v1","diagonal_title")]+
             [("signal_both_title","mean_title")])
    with np.load("m24/u41.npz") as actual:
        for name,keys in [("u38",MODELS),("u37",("diagonal","diagonal_title"))]:
            with np.load("m24/"+name+".npz") as ref:
                for task in TASKS:
                    for k in keys:
                        np.testing.assert_array_equal(actual[task+"_"+k],ref[task+"_"+k])
