"""Fixed product of training rarity and contextual distance. No tuned coefficients."""
import numpy as np
import torch
from torch.nn import functional as F
from pooling import contextual,tensors,TOK,OUT,session
from nano import ROOT,read,save,sha,digest
import screen
from development import data,TASKS


@torch.no_grad()
def generate(z,info,texts):
    s=session()
    rows=[v.ids for v in TOK.encode_batch(texts)]
    packs=[tensors(rows[i:i+32],contextual(rows[i:i+32],s)) for i in range(0,len(rows),32)]
    for seed in (25,26,27):
        path=OUT/f"idf-{seed}.npy"
        assert sha(path)==info[str(seed)]["table"]
        table=torch.tensor(np.load(path))
        q=[]
        for ids,mask,h,_ in packs:
            v=h*mask[:,:,None]
            unit=F.normalize(v,dim=2)
            center=F.normalize(v.sum(1))[:,None]
            distinct=1+.5*(1-(unit*center).sum(2))
            w=table[ids]*distinct
            q.append(F.normalize((v*w[:,:,None]).sum(1)).numpy())
        yield "L1",seed,np.vstack(q)


def compare():
    rng=np.random.default_rng(251212)
    results={}
    draws=[]
    for t in TASKS:
        _,_,gold,meta=data(t)
        arrays=[]
        for report,k,seeds in (("combination","L1",[25,26,27]),("idf","K2",[25,26,27]),("pooling","K3",[0])):
            p=ROOT/f"{report}_delta.npz"
            r=read(ROOT/f"{report}.json")
            assert r["tasks"][t]["baseline"]["inputs"]==meta and sha(p)==r["paired"]
            with np.load(p) as f:
                arrays.append(np.mean([f[f"{t}_{k}_{s}"] for s in seeds],axis=0))
        d=np.column_stack([arrays[0]-a for a in arrays[1:]])
        group=[g[0] for g in gold] if t=="squad" else np.arange(len(gold))
        _,b=screen.bootstrap(group,d,rng)
        draws.append(b)
        results[t]=[screen.estimate(d[:,i].mean(),b[:,i]) for i in range(2)]
    results["macro"]=[screen.estimate(np.mean([results[t][i][0] for t in TASKS]),np.mean(draws,axis=0)[:,i]) for i in range(2)]
    a=read(ROOT/"combination.json")["arms"]["L1"]
    results["repeat"]=bool(a["advance"] and len(a["seed_means"])==3 and min(v[0] for v in results["macro"])>0)
    save(OUT/"versus.json",dict(order=["L1-K2","L1-K3"],results=results,source=sha(__file__)))
    print(results["macro"],results["repeat"])


if __name__=="__main__":
    r=read(ROOT/"idf.json")
    a=r["arms"]["K2"]
    assert len(a["seed_means"])==3 and min(a["seed_means"])>0 and min(a[t][0] for t in TASKS)>=0
    screen.evaluate("combination",dict(source=sha(__file__),idf=sha(ROOT/"idf.json"),pool=sha(ROOT/"pooling.json")),r["inputs"]["seeds"],generate)
    compare()
