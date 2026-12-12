"""Exploratory T2 sensitivity only. The strict T2 failed its input check."""
import math
from pathlib import Path
import sys
import numpy as np
import enterprise as e
from enterprise import t,sha,save,read

FILE = Path("m24/t2_bounds.json")
CASES = ("first","second","both","either")


def alternatives(i,x,y,gold,ranks,overlap):
    if x+1!=y or y not in gold[i] or x in gold[i] or sum(x in g or y in g for g in gold)!=1:
        raise ValueError("link")
    out = dict(group=e.groups(gold),top=ranks,overlap=overlap)
    for case in CASES:
        labels = gold.copy()
        g = dict(gold[i])
        del g[y]
        labels[i] = g
        if case in ("first","both","either"):
            g[x] = 1
        if case in ("second","both"):
            g[y] = 1
        for k,v in zip(t.MODELS_USED,ranks,strict=True):
            row = v.copy()
            if case=="either":
                replace = False
                for j,d in enumerate(v[i]):
                    if d in (x,y):
                        row[i,j] = -1 if replace else x
                        replace = True
            a,b = t.values(row,labels)
            scores = t.independent(row,labels)
            np.testing.assert_allclose(t.ndcg(a,b),scores,atol=1.e-12,rtol=0)
            if case=="either":
                before = sum(1/math.log2(j+2) for j,d in enumerate(v[i]) if d!=y and d in gold[i])
                addition = max([0]+[1/math.log2(j+2) for j,d in enumerate(v[i]) if d in (x,y)])
                ideal = sum(1/math.log2(j+2) for j in range(min(10,len(gold[i]))))
                np.testing.assert_allclose(scores[i],(before+addition)/ideal,atol=1.e-12,rtol=0)
            out[case+"_"+k],out[case+"_ideal"] = a,b
    return out


def report(a,i):
    results = {}
    common = None
    for case in CASES:
        rows = {k:a[case+"_"+k] for k in (*t.MODELS_USED,"ideal")}
        results[case] = e.summary(dict(rows,group=a["group"],overlap=a["overlap"]))
        v,u = [t.ndcg(rows[k],rows["ideal"]) for k in t.MODELS_USED]
        delta = np.delete(u-v,i)
        if common is not None:
            np.testing.assert_array_equal(common,delta)
        common = delta
    changes = [r["delta"] for r in results.values()]
    return dict(cases=results,range=[min(changes),max(changes)],
                unrestricted=((common.sum()+np.array([-1,1]))/(len(common)+1)).tolist())


def finish():
    if FILE.exists() or FILE.with_suffix(".npz").exists():
        raise FileExistsError(FILE)
    spec,gold,overlap,ranks,index,r = e.completed(True)
    a = alternatives(spec["affected"],spec["first"],spec["second"],gold,ranks,overlap)
    with FILE.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,**a)
    save(FILE,dict(label="Exploratory ID ambiguity only. Registered T2 incomplete.",job=spec,
         worker={k:v for k,v in index.items() if k!="shards"},ranking=r,
         paired=sha(FILE.with_suffix(".npz")),results=report(a,spec["affected"]),seed=20261213,draws=t.DRAWS))
    verify()


def verify():
    r = read(FILE)
    p = FILE.with_suffix(".npz")
    if (r["paired"]!=sha(p) or r["job"]["lock"]!=t.LOCK or r["seed"]!=20261213 or r["draws"]!=t.DRAWS):
        raise ValueError("receipt")
    with np.load(p) as f:
        if report(f,r["job"]["affected"])!=r["results"]:
            raise ValueError("score replay")
    print("Bounded T2 verified",r["results"])


def check():
    g = [{1:1},{2:1}]
    top = np.array([[list(range(10)),list(range(10))],[[1,0,*range(2,10)],list(range(10))]])
    a = alternatives(0,0,1,g,top,np.zeros((2,2),bool))
    r = report(a,0)
    c = r["cases"]
    np.testing.assert_allclose(r["unrestricted"],[-.5,.5])
    np.testing.assert_allclose(r["range"],[-(1-1/math.log2(3))/2,(1-1/math.log2(3))/2])
    assert c["either"]["delta"]==c["both"]["delta"]==0 and c["first"]["delta"]<0<c["second"]["delta"]
    print("Ambiguity fixtures passed")


if __name__=="__main__":
    {"query":lambda:e.query(True),"finish":finish,"verify":verify,"check":check}[sys.argv[1]]()
