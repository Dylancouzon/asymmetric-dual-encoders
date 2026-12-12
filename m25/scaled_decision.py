"""R2.10 pilot and conditional refits. This is the only J decision entry point."""
import sys
import numpy as np
from scaled import ARMS,OUT,ROOT,sha,read,save,digest,mine,fit
from roster import reconcile
import screen


def assess(tag,arms,seeds):
    records={}
    for a in arms:
        for s in seeds:
            f=OUT/f"{a}-{s}.npz"
            r=read(f.with_suffix(".json"))
            assert (r["arm"],r["seed"])==(a,s) and r["source"]==sha("m25/scaled.py")
            assert r["predictions"]==sha(f) and r["checkpoint"]==sha(f.with_suffix(".pt"))
            assert r["training"]==read(OUT/f"mine-{s}.json")
            assert r["training"]["sha"]==sha(OUT/f"mine-{s}.npz")
            records[f.stem]=r
    def generate(z,state,texts):
        for k,r in state.items():
            t,=[k for k,v in r["queries"].items() if v==digest(texts)]
            with np.load(OUT/f"{k}.npz") as q:
                yield r["arm"],r["seed"],q[t]
    screen.evaluate(tag,dict(source=sha(__file__),records=records),records,generate)
    reconcile(tag)
    r=read(ROOT/f"{tag}.json")
    assert set(r["arms"])==set(arms)
    choices={}
    for arm in arms:
        v=r["arms"][arm]
        means=np.mean([v[t+"_seeds"] for t in ("squad","esci")],axis=0)
        assert len(means)==len(seeds) and abs(means.mean()-v["macro"][0])<1e-12
        repeat=bool(means[0]>=.002)
        advance=bool(len(means)==3 and repeat and means.mean()>=.003 and means.min()>0
                     and min(v[t][0] for t in ("squad","esci"))>=0)
        choices[arm]=dict(refit=repeat,advance=advance,seeds=seeds,first=float(means[0]))
    save(ROOT/f"{tag}_stage.json",dict(input=sha(ROOT/f"{tag}.json"),source=sha(__file__),decisions=choices))
    print(choices)


def eligible():
    tag="scaled"
    reconcile(tag)
    r=read(ROOT/"scaled_stage.json")
    assert r["input"]==sha(ROOT/"scaled.json") and r["source"]==sha(__file__)
    assert set(r["decisions"])==set(ARMS)
    raw=read(ROOT/"scaled.json")
    keep=[]
    for arm,v in r["decisions"].items():
        gain=raw["arms"][arm]["macro"][0]
        assert abs(v["first"]-gain)<1e-12 and v["refit"]==(v["first"]>=.002)
        assert v["seeds"]==[25] and not v["advance"]
        if v["refit"]:
            keep.append(arm)
    return sorted(keep)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        assess("scaled",ARMS,[25])
    else:
        keep=eligible()
        print("refit",keep,flush=True)
        if sys.argv[1]=="mine":
            assert keep and int(sys.argv[2]) in (26,27)
            mine(int(sys.argv[2]),False)
        elif sys.argv[1]=="fit":
            assert sys.argv[2] in keep and int(sys.argv[3]) in (26,27)
            fit(sys.argv[2],int(sys.argv[3]))
        elif sys.argv[1]=="repeat":
            assert keep
            assess("scaled3",keep,[25,26,27])
        else:
            assert sys.argv[1]=="list"
