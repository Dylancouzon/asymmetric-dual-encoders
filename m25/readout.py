"""Fixed teacher geometry and new readout probes, no relevance test."""
import sys
from itertools import combinations
import numpy as np
import torch
import time

from backbone import Nano,OUT,split,tensors,guard
from nano import ROOT,read,save,sha,digest,norm,session,raw


@torch.no_grad()
def features(m,rows):
    ids,mask = tensors(rows,next(m.parameters()).device)
    h = m.states(ids,mask)
    weights = mask[:,:,None].float()
    pool = lambda x:(x*weights).sum(1)/weights.sum(1)
    pooled = {f"l{i}":pool(h[i]) for i in (2,4,6,8,10,12)}
    last = h[12]
    ends = mask.sum(1)-1
    index = torch.arange(len(rows),device=ids.device)
    cls,sep = last[:,0],last[index,ends]
    middle = (last*weights).sum(1)-cls-sep
    content = middle/(ends[:,None]-1).clamp(min=1)
    centered = last-pooled["l12"][:,None]
    cat = torch.cat([pooled[f"l{i}"] for i in (12,8,4)],1)
    extra = dict(cls=cls,sep=sep,content=content,special=(cls+sep)*.5-content,
                 edge=last[index,ends-1]-last[:,1],std=pool(centered.square()).sqrt(),
                 mad=pool(centered.abs()),original=m.head(cat))
    return {k:v.cpu().numpy() for k,v in {**pooled,**extra}.items()}


def extract(smoke=False):
    start=time.monotonic()
    assert read(OUT/"parity.json")["source"]==sha("m25/backbone.py")
    rows,y,ix=split()
    model=Nano().eval().to("mps")
    s=session()
    order=np.argsort(list(map(len,rows)),kind="stable")
    parts=[]
    for j in range(0,len(rows),1024):
        pos=order[j:j+1024]
        file=OUT/f"features-{j}.npz"
        receipt=file.with_suffix(".json")
        key=[sha(__file__),sha(OUT/"parity.json"),digest(ix[pos].tolist())]
        if not receipt.exists():
            items=[features(model,[rows[i] for i in pos[k:k+64]]) for k in range(0,len(pos),64)]
            batch={key_:np.vstack([r[key_] for r in items]) for key_ in items[0]}
            ref=norm(raw(s,[rows[i] for i in pos[:16]])[0])
            error=float(abs(ref-norm(batch["original"][:16])).max())
            assert error<1e-5,error
            with file.open("xb") as f:
                np.savez(f,**batch)
            save(receipt,[key,sha(file),error])
        assert read(receipt)[:2]==[key,sha(file)]
        parts.append(read(receipt))
        print(j+len(pos),guard(start),flush=True)
        if smoke:
            return
    save(OUT/"features.json",dict(ordered=digest(ix.tolist()),shards=parts,source=sha(__file__)))


def load():
    rows,y,ix=split()
    meta=read(OUT/"features.json")
    assert meta["ordered"]==digest(ix.tolist()) and meta["source"]==sha(__file__)
    lengths=np.asarray(list(map(len,rows)))
    order=np.argsort(lengths,kind="stable")
    values={}
    for i,(key,h,_) in enumerate(meta["shards"]):
        path=OUT/f"features-{1024*i}.npz"
        assert sha(path)==h and key==[sha(__file__),sha(OUT/"parity.json"),digest(ix[order[i*1024:(i+1)*1024]].tolist())]
        with np.load(path) as f:
            for k in f.files:
                values.setdefault(k,[]).append(f[k])
    f={k:np.vstack(v)[np.argsort(order)] for k,v in values.items()}
    assert all(len(x)==20480 for x in f.values())
    return f,y,lengths-2


def ridge(x,target,train):
    mu=x[train].mean(0)
    rms=np.maximum(x[train].std(0),1e-5)
    bias=target[train].mean(0)
    a=(x[train]-mu)/rms
    b=target[train]-bias
    w=np.linalg.solve(a.T@a+.1*len(train)*np.eye(a.shape[1]),a.T@b)
    return (x[16384:]-mu)/rms@w+bias


def evaluate():
    start=time.monotonic()
    f,y,length=load()
    base=norm(f["original"])
    out=dict(script=sha(__file__),features=sha(OUT/"features.json"),geometry={},probes={})
    head=Nano().head.weight.detach().numpy().astype(float)
    held=y[16384:].astype(float)
    # Anchors are a distinct subset of training targets, equally weighted by source.
    anchors=y[np.r_[0:512,8192:8704]].astype(float)
    def values(q):
        cos=(q*held).sum(1)
        err=(((q-held)@anchors.T)**2).mean(1)
        return [[float(np.mean(z[s])) for z in (cos,err)] for s in (slice(None,2048),slice(2048,None))]
    init=values(base[16384:])
    out["baseline"]=init
    print("base",init,flush=True)
    for n in (1,2,3):
        for which in combinations(range(3),n):
            w=np.column_stack([head[:,j*384:(j+1)*384] for j in which])
            u,s,_=np.linalg.svd(w,full_matrices=False)
            rank=int((s>1e-8*s.max()).sum())
            bound=np.linalg.norm(held@u[:,:rank],axis=1)
            name="+".join(str(12-4*j) for j in which)
            out["geometry"][name]=dict(rank=rank,cosine_bound=[float(x.mean()) for x in np.split(bound,2)])
            print(name,out["geometry"][name],flush=True)
    maps=dict(head=np.hstack([f["l12"],f["l8"],f["l4"]]),output=base)
    maps.update({k:v for k,v in f.items() if k!="original"})
    maps["length"]=maps["head"]
    train=np.arange(16384)
    target=y-base
    for name,x in maps.items():
        if name=="length":
            short=length<=8
            r=np.where(short[16384:,None],ridge(x,target,train[short[train]]),ridge(x,target,train[~short[train]]))
        else:
            r=ridge(x,target,train)
        v=values(norm(base[16384:]+r))
        gains=np.array(v)-np.array(init)
        out["probes"][name]=dict(delta_cosine=gains[:,0].tolist(),delta_anchor_mse=gains[:,1].tolist(),
                                positive_both=bool((gains[:,0]>0).all() and (gains[:,1]<0).all()))
        print(name,out["probes"][name],guard(start)[0],flush=True)
    save(OUT/"readout.json",out)


if __name__=="__main__":
    if sys.argv[1]=="eval":
        evaluate()
    else:
        extract(sys.argv[1]=="smoke")
