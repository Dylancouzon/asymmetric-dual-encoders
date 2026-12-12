"""U7 control for query dependence and stability to training subset."""
import hashlib
import json
from pathlib import Path

import numpy as np

from compare import SEED,bootstrap
from directions import train_data,norm
from rule_scores import models
from rules import OUT,flatten,fit,interpret,predict,sha
from screen import TASKS,load_task,exact
from universal import base

NAMES = ("full","half0","half1","mean")


def run():
    rec,original,fe,tok = models()
    data = {}
    ids,t = train_data(data)
    if data!=rec["inputs"]:
        raise ValueError("training changed")
    w = base()
    z,split = [],[]
    for bag in ids:
        i,c = np.unique(bag,return_counts=True)
        z.append(np.sqrt(c.astype("f"))@w[i])
        split.append(hashlib.sha256(np.sort(np.array(bag,"<i4")).tobytes()).digest()[0]%2)
    y = t-norm(np.stack(z))
    bias = y.mean(0)
    report = dict(script=sha(__file__),original=sha("m24/u7.json"),status="Exploratory, same dev tasks",
                  samples={},tasks={})
    trees = dict(full=original["correction"])
    for k in range(2):
        selected = np.array(split)==k
        subset = [bag for bag,take in zip(ids,selected,strict=True) if take]
        arm = f"half{k}"
        flat = flatten(subset)
        model = fit(y[selected],*flat)
        np.testing.assert_allclose(predict(model,*flatten([subset[0]]))[0],interpret(model,subset[0]),atol=1e-6)
        path = OUT/f"{arm}.npy"
        with path.open("xb") as f:
            np.save(f,model)
        trees[arm] = model
        report["samples"][arm] = dict(n=len(subset),hash=sha(path))
        print(arm,len(subset),flush=True)
    samples,means,pairs = [],[],{}
    rng = np.random.default_rng(SEED)
    for task in TASKS:
        d,q,ids,gold,meta = load_task(task)
        x,p = flatten([e.ids for e in tok.encode_batch_fast(q)])
        v1 = np.stack(list(fe.query_embed(q,batch_size=64)))
        half = "source" if task in ("squad","esci") else "forums"
        ref = Path(f"m24/u1_{half}.npz")
        with np.load(ref) as data:
            if ids!=data[task+"_qids"].tolist():
                raise ValueError("order")
            discount = 1/np.log2(np.arange(2,12))
            counts = data[task+"_ideal_count"]
            baseline = np.unpackbits(data[task+"_v1"],axis=1)[:,:10]@discount/discount.cumsum()[counts-1]
        scores = []
        for arm in NAMES:
            shift = bias if arm=="mean" else predict(trees[arm],x,p)
            hits,score = exact(norm(v1+shift),d,gold)
            outcomes = np.packbits(hits,axis=1)
            if arm=="full":
                with np.load("m24/u7.npz") as old:
                    if not np.array_equal(outcomes,old[task+"_correction"]):
                        raise ValueError("U7 mismatch")
            pairs[task+"_"+arm] = outcomes
            scores.append(score-baseline)
        matrix = np.column_stack(scores+[s-scores[-1] for s in scores[:-1]])
        means.append(matrix.mean(0))
        samples.append(bootstrap(task,ids,matrix,rng)[1])
        report["tasks"][task] = dict(zip(NAMES,means[-1][:4].tolist(),strict=True))
        print(task,report["tasks"][task],flush=True)
    ci = np.percentile(np.mean(samples,axis=0),[2.5,97.5],axis=0)
    names = list(NAMES)+[s+"_vs_mean" for s in NAMES[:-1]]
    report["macro"] = {n:[v,*ci[:,i]] for i,(n,v) in enumerate(zip(names,np.mean(means,axis=0)))}
    print(report["macro"])
    with Path("m24/rule_controls.npz").open("xb") as f:
        np.savez_compressed(f,**pairs)
    report["paired"] = sha("m24/rule_controls.npz")
    with Path("m24/rule_controls.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
