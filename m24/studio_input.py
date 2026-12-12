"""Build numerical inputs locally. No labels, text, document vectors, or query IDs leave the laptop."""
import json
from pathlib import Path
import numpy as np

from directions import train_data, norm
from project import design
from rule_scores import models
from screen import TASKS,load_task
from universal import ROOT,base,sha

PACK = ROOT/"studio"


def prepare():
    PACK.mkdir(exist_ok=False)
    control,_,fe,_ = models()
    info = {}
    bags,t = train_data(info)
    if info!=control["inputs"]:
        raise ValueError("screen")
    z = norm(design(bags)[0]@base())
    queries = []
    lengths = []
    for task in TASKS:
        _,texts,_,_,_ = load_task(task)
        queries.append(np.stack(list(fe.query_embed(texts,batch_size=64))))
        lengths.append(len(texts))
    np.savez(PACK/"inputs.npz",z=z,t=t,q=np.vstack(queries))
    with (PACK/"local.json").open("x") as f:
        json.dump(dict(inputs=info,script=sha(__file__),size=lengths,data=sha(PACK/"inputs.npz")),f)
    print(len(z),lengths,sha(PACK/"inputs.npz"))


if __name__=="__main__":
    prepare()
