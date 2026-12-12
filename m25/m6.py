"""Three matched fits. Compare the joint model directly with both components."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from multiview import OUT, guard, tensors, Nano, TOK, data, TASKS
from nano import ROOT, read, save, sha, digest
import screen


def inputs():
    assert read("m25/sources_decision.json")["arms"]["M6"]["refit"]
    assert sha("m25/idf.json")==sha(ROOT/"idf.json")
    records={}
    for s in screen.SEEDS:
        r=read(OUT/f"I5-{s}.json")
        assert r["arm"]=="I5" and r["seed"]==s and r["inputs"]==sha("m25/ranking.py")
        if s==25:
            assert r==read("m25/multiview.json")["inputs"]["records"]["I5-25"]
        else:
            assert r["source"]==sha("m25/multiview.py")
        ref=read("m25/idf.json")["inputs"]["seeds"][str(s)]
        assert r["bank"]==sha(OUT/f"bank-{s}.npz")==ref["bank"]
        assert sha(OUT/f"idf-{s}.npy")==ref["table"]
        assert sha(OUT/f"I5-{s}.pt")==r["checkpoint"]
        assert sha(OUT/f"I5-{s}.npz")==r["predictions"]
        records[s]=r
    return dict(source=sha(__file__),records=records,idf=sha("m25/idf.json"),pilot=sha("m25/sources.json"))


@torch.no_grad()
def generate(z,records,texts):
    start=time.monotonic()
    rows=[v.ids for v in TOK.encode_batch(texts)]
    for s,r in records.items():
        task,=[k for k in TASKS if digest(texts)==r["queries"][k]]
        with np.load(OUT/f"I5-{s}.npz") as file:
            yield "I5",s,file[task]
        net=Nano().eval()
        net.load_state_dict(torch.load(OUT/f"I5-{s}.pt",map_location="cpu",weights_only=True))
        table=torch.tensor(np.load(OUT/f"idf-{s}.npy"))
        result=[]
        for i in range(0,len(rows),32):
            ids,mask=tensors(rows[i:i+32])
            h=net.states(ids,mask)
            out=net.head(torch.cat([h[j] for j in (12,8,4)],dim=-1))
            result.append(F.normalize((out*(table[ids]*mask)[:,:,None]).sum(1)))
            guard(start)
        yield "M6",s,torch.cat(result).numpy()


def compare():
    rng=np.random.default_rng(251212)
    results={}
    draws=[]
    report=read(ROOT/"m6.json")
    for t in TASKS:
        _,_,gold,meta=data(t)
        for k,name in [("M6","sources"),("I5","multiview")]:
            pilot=read(f"m25/{name}.json")
            assert pilot["tasks"][t]["variants"][k]["25"]==report["tasks"][t]["variants"][k]["25"]
        arrays=[]
        for tag,k in [("m6","M6"),("idf","K2"),("m6","I5")]:
            p=ROOT/f"{tag}_delta.npz"
            r=read(ROOT/f"{tag}.json")
            assert r["tasks"][t]["baseline"]["inputs"]==meta and sha(p)==r["paired"]
            with np.load(p) as f:
                arrays.append(np.mean([f[f"{t}_{k}_{s}"] for s in screen.SEEDS],axis=0))
        d=np.column_stack([arrays[0]-a for a in arrays[1:]])
        group=[g[0] for g in gold] if t=="squad" else np.arange(len(gold))
        _,b=screen.bootstrap(group,d,rng)
        draws.append(b)
        results[t]=[screen.estimate(d[:,i].mean(),b[:,i]) for i in range(2)]
    results["macro"]=[screen.estimate(np.mean([results[t][i][0] for t in TASKS]),np.mean(draws,axis=0)[:,i]) for i in range(2)]
    a=report["arms"]["M6"]
    results["repeat"]=bool(a["advance"] and len(a["seed_means"])==3 and min(v[0] for v in results["macro"])>0)
    save(OUT/"m6_decision.json",dict(order=["M6-K2","M6-I5"],results=results,source=sha(__file__),input=sha(ROOT/"m6.json")))
    print(results["macro"],results["repeat"])


if __name__=="__main__":
    info=inputs()
    screen.evaluate("m6",info,info["records"],generate)
    compare()
