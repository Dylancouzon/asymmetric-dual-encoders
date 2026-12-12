"""Fail closed on incomplete pilot reports before relying on refit decisions."""
import sys
import numpy as np
from nano import ROOT,sha
from stage import required,decision,check,read


def reconcile(tag):
    raw=read(check(tag))
    assert raw["source"]==sha("m25/screen.py")
    with np.load(ROOT/f"{tag}_delta.npz") as z:
        names=set()
        for key,r in raw["inputs"]["records"].items():
            path=ROOT/"r2"/(key+".npz")
            assert r==read(path.with_suffix(".json")) and sha(path)==r["predictions"]
            with np.load(path) as q:
                for task,table in raw["tasks"].items():
                    assert r["queries"][task]==table["baseline"]["inputs"]["formatted_queries"]
                    assert q[task].shape==(1024,1024)
                    a,s=r["arm"],r["seed"]
                    i=next(i for i,k in enumerate(raw["inputs"]["records"].values()) if k["arm"]==a and k["seed"]==s)
                    j=sum(k["arm"]==a for k in list(raw["inputs"]["records"].values())[:i])
                    k=f"{task}_{a}_{s}"
                    names.add(k)
                    delta=z[k]
                    assert delta.shape==(1024,) and np.isfinite(delta).all()
                    diff=table["variants"][a][str(s)]["ndcg"]-table["baseline"]["ndcg"]
                    assert abs(delta.mean()-diff)<1e-12
                    assert abs(delta.mean()-raw["arms"][a][task+"_seeds"][j])<1e-12
        assert names==set(z.files)


def complete(tag):
    reconcile(tag)
    prefix,n={"continued":("C",7),"preferences":("D",8)}[tag]
    pilot=required(tag)
    raw=read(check(tag))
    roster={prefix+str(i+1) for i in range(n)}
    assert set(pilot["arms"])==roster==set(raw["arms"])
    assert set(raw["inputs"]["records"])=={k+"-25" for k in roster}
    assert all(set(t["variants"])==roster for t in raw["tasks"].values())
    assert pilot["arms"]==decision(raw)
    return sorted(k for k,v in pilot["arms"].items() if v["refit"])


if __name__=="__main__":
    print(" ".join(complete(sys.argv[1])))
