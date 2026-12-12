"""Check the real code path independently of benchmark relevance scores."""
import json
from pathlib import Path
import numpy as np

from capacity import probe,normalized
from directions import PACK,base,get_vectors,infer,query_ids,sha
from screen import TASKS,load_task


def run():
    model_path = PACK/"extra.npz"
    if sha(model_path)!=json.loads(Path("m24/u6.json").read_text())["training"]["extra"]:
        raise ValueError("unexpected model")
    w = base()
    with np.load(model_path) as f:
        model = dict(f)
    ids = query_ids(["python calls rust","rust calls python"])
    distances = {arm:float(np.linalg.norm(v[0]-v[1])) for arm,v in infer(ids,w,model)}
    assert distances["ordered"]>0 and distances["bag"]==distances["v1"]==0
    rec = dict(script=sha(__file__),distance=distances,sets={})
    for name in TASKS:
        ids = query_ids(load_task(name)[1])
        target,_ = get_vectors("query_"+name)
        # If any entry of A.T @ teacher is positive, zero cannot solve NNLS.
        zero = sum((w[bag]@t).max()<=0 for bag,t in zip(ids,target,strict=True))
        error = []
        for i in np.linspace(0,len(ids)-1,32,dtype=int):
            a = w[np.unique(ids[i])].astype("d").T
            t = target[i].astype("d")
            z,_,s,r,*_ = probe(ids[i],t,w)
            projected = a@np.linalg.pinv(a)@t
            error.append(max(abs(s-normalized(projected)).max(),abs(r-normalized(z+.25*(t-projected))).max()))
        assert max(error)<1e-8
        rec["sets"][name] = dict(zero_optimum=int(zero),checked=len(error),max_abs=float(max(error)))
    print(rec)
    with Path("m24/check_directions.json").open("x") as f:
        json.dump(rec,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
