"""Reconstruct paired effects from private arrays with independent bootstrap arithmetic."""
import math
import sys
import numpy as np
from nano import ROOT,sha,save,read,STELLA
from development import data
from backbone import OUT


def replay(tag):
    r=read(ROOT/f"{tag}.json")
    f=ROOT/f"{tag}_delta.npz"
    assert r["paired"]==sha(f)
    result=dict(script=sha(__file__),report=sha(ROOT/f"{tag}.json"),tasks={})
    rng=np.random.default_rng(251212)
    pools=[]
    with np.load(f) as paired:
        for task in ("squad","esci"):
            _,_,gold,meta=data(task)
            assert r["tasks"][task]["baseline"]["inputs"]==meta
            rows=[]
            out={}
            for k,a in r["arms"].items():
                seeds=list(r["tasks"][task]["variants"][k])
                v=np.array([paired[f"{task}_{k}_{s}"] for s in seeds]).mean(0)
                assert abs(math.fsum(v)/len(v)-a[task][0])<1e-12
                out[k]=dict(better=int((v>0).sum()),worse=int((v<0).sum()),equal=int((v==0).sum()),
                            gain=math.fsum(v[v>0])/len(v),loss=math.fsum(v[v<0])/len(v))
                rows.append(v)
            result["tasks"][task]=out
            keys=[g[0] for g in gold] if task=="squad" else list(range(len(gold)))
            groups=sorted(set(keys))
            ids={k:i for i,k in enumerate(groups)}
            index=np.array([ids[k] for k in keys])
            draws=[]
            for _ in range(100):
                x=rng.integers(0,len(groups),(100,len(groups)))
                weights=np.array([np.bincount(row,minlength=len(groups)) for row in x])[:,index]
                draws.append(weights@np.stack(rows).T/weights.sum(1,keepdims=True))
            b=np.vstack(draws)
            pools.append(b)
            for i,a in enumerate(r["arms"].values()):
                np.testing.assert_allclose(np.quantile(b[:,i],[.025,.975]),a[task][1:],atol=1e-12)
        for i,a in enumerate(r["arms"].values()):
            np.testing.assert_allclose(np.quantile((pools[0][:,i]+pools[1][:,i])/2,[.025,.975]),a["macro"][1:],atol=1e-12)
    save(OUT/f"{tag}_audit.json",result)
    print(tag,"verified",flush=True)


if __name__=="__main__":
    for tag in sys.argv[1:]:
        replay(tag)
