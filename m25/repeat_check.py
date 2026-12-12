"""Independent resampling and decision check from the paired score arrays."""
import math
import numpy as np
from nano import ROOT,sha,read,save


def check():
    p=ROOT/"r2"/"repeat"
    report=read(p/"report.json")
    assert report["source"]==sha("m25/repeat.py") and report["paired"]==sha(p/"scores.npz")
    assert report["candidate"]==sha("m25/m6_export.json") and report["baseline"]==sha("m25/baseline.json")
    assert report["cohort"]==sha("m25/repeat_cohort.json") and report["docs"]==sha(p/"done.json")
    assert report["draws"]==10000 and report["seed"]==251212
    rng=np.random.default_rng(251212)
    points=[]
    draws=[]
    out={}
    with np.load(p/"scores.npz") as pairs:
        for t in ("squad","esci"):
            a=report["tasks"][t]
            queries=read(p/f"{t}.json")
            assert read("m25/repeat_cohort.json")[t]["private"]==sha(p/f"{t}.json")
            base,new=pairs[t]
            assert len(base)==len(new)==len(queries["ids"])==1024
            assert abs(math.fsum(base)/1024-a["base"]["ndcg"])<1e-12
            assert abs(math.fsum(new)/1024-a["candidate"]["ndcg"])<1e-12
            change=new-base
            labels=[row[0] for row in queries["gold"]] if t=="squad" else list(range(len(change)))
            keys=sorted(set(labels))
            assert len(keys)==a["groups"]
            idx={key:i for i,key in enumerate(keys)}
            col=np.array([idx[x] for x in labels])
            samples=[]
            for _ in range(100):
                selections=rng.integers(0,len(keys),(100,len(keys)))
                weights=np.stack([np.bincount(row,minlength=len(keys)) for row in selections])[:,col]
                samples.extend((weights@change/weights.sum(1)).tolist())
            draws.append(samples)
            points.append(math.fsum(change)/len(change))
            np.testing.assert_allclose(a["delta"],[points[-1],*np.quantile(samples,[.025,.975])],rtol=0,atol=1e-12)
            out[t]=dict(wins=int(sum(new>base)),losses=int(sum(base>new)),ties=int(sum(base==new)),
                        gain=math.fsum(change[change>0])/1024,loss=math.fsum(change[change<0])/1024)
            assert [out[t][k] for k in ("wins","losses","ties")]==[a[k] for k in ("better","worse","equal")]
    macro=[sum(points)/2,*np.quantile(np.mean(draws,axis=0),[.025,.975]).tolist()]
    np.testing.assert_allclose(report["macro"],macro,rtol=0,atol=1e-12)
    assert report["repeat"]==(min(points)>=0 and sum(points)>=.006)
    assert report["target"]==(min(points)>0 and sum(points)>=.020 and macro[1]>0)
    save(p/"audit.json",dict(source=sha(__file__),report=sha(p/"report.json"),tasks=out,macro=macro))
    print(out,macro)


if __name__=="__main__":
    check()
