"""Separate tolerance to edits from the level of clean effectiveness."""
import time
import numpy as np
from nano import ROOT,sha,save,read
from screen import bootstrap,estimate
from development import data,TASKS


def main():
    start=time.monotonic()
    r=read("m25/m6_edits.json")
    path=ROOT/"r2"/"m6_edits.npz"
    assert sha(path)==r["paired"]
    rng=np.random.default_rng(r["seed"])
    keys=["sub","brief","suffix"]
    result=dict(source=sha(__file__),inputs=sha("m25/m6_edits.json"),tasks={},macro={})
    points=[]
    draws=[]
    with np.load(path) as z:
        for t in TASKS:
            task=r["tasks"][t]
            _,_,gold,meta=data(t)
            assert meta==task["inputs"] and task["start"]==256 and task["end_exclusive"]==512
            gold=gold[256:512]
            groups=[g[0] for g in gold] if t=="squad" else np.arange(len(gold))
            def paired(k):
                y=np.column_stack([z[f"{t}_{k}_{i}"] for i in (0,1)])
                np.testing.assert_allclose(y.mean(0),[s["ndcg"] for s in task["results"][k]["scores"]],atol=1e-12,rtol=0)
                return y
            intact=paired("original")
            d=np.stack([paired(k)-intact for k in keys],axis=1)
            difference=d[:,:,1]-d[:,:,0]
            n,b=bootstrap(groups,difference,rng)
            assert n==task["groups"]
            points.append(d.mean(0))
            draws.append(b)
            result["tasks"][t]={k:dict(nano=float(points[-1][j,0]),m6=float(points[-1][j,1]),
                                          change=estimate(difference[:,j].mean(),b[:,j])) for j,k in enumerate(keys)}
    means=np.mean(points,axis=0)
    for j,k in enumerate(keys):
        change=means[j,1]-means[j,0]
        assert abs(change-(r["macro"][k][0]-r["macro"]["original"][0]))<1e-12
        result["macro"][k]=dict(nano=float(means[j,0]),m6=float(means[j,1]),
                                change=estimate(change,np.mean(draws,axis=0)[:,j]))
    assert time.monotonic()-start<120
    print(result["macro"])
    save(ROOT/"r2"/"sensitivity.json",result)


if __name__=="__main__":
    main()
