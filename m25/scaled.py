"""Scaled clean experiments, training-only mining with immutable input receipts."""
import os
import sys
import time
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from nano import ROOT,BASE,STELLA,sha,save,read,fit_inputs,digest,raw,norm,session
from backbone import OUT,guard,split,Nano,tensors
from learn import DEV,TOK,predict,TASKS,data,evaluate
from eligible import verify

ARMS=tuple(f"J{i}" for i in range(1,7))


def bank():
    docs=[]
    hashes=[]
    for tag,folder,key in (("u5","paragraphs","docs"),("u4","judged","titles")):
        src=Path(os.environ["M24_INPUT"])/folder
        r=read(src/"meta.json")
        assert r==read(f"m24/{tag}_source.json")["manifest"]["inputs"]["data"]
        assert r["teacher"]==STELLA and r["teacher_code"]==sha("m7src/teacher.py")
        file=src/f"{key}.npy"
        assert sha(file)==r[key]["sha"]
        d=np.load(file,mmap_mode="r")
        assert d.shape==(r.get("n_docs",r.get("n_documents")),1024) and d.dtype==np.float32
        np.testing.assert_allclose(np.linalg.norm(d,axis=1),1.,atol=1e-5)
        docs.append(d)
        hashes.append(sha(file))
    return docs,hashes


def cohort(seed):
    _,_,old=split()
    ids,ptr,mats=fit_inputs()
    rng=np.random.default_rng(seed)
    ix=rng.permutation(np.concatenate([rng.choice(np.setdiff1d(np.arange(lo,lo+65536),old),16384,replace=False)
                                       for lo in (0,65536)]))
    assert len(set(ix))==32768 and not set(ix)&set(old)
    rows=[ids[ptr[i]:ptr[i+1]] for i in ix]
    return rows,np.stack([mats[i//4096][i%4096] for i in ix]),ix


def top(scores,k):
    pos=np.argpartition(-scores,k-1,axis=1)[:,:k]
    for i,s in enumerate(scores):
        boundary=s[pos[i]].min()
        cand=np.flatnonzero(s>=boundary)
        pos[i]=cand[np.argsort(-s[cand],kind="stable")[:k]]
    return pos


def mine(seed,smoke):
    start=time.monotonic()
    token=verify()
    rows,y,ix=cohort(seed)
    docs,hashes=bank()
    if smoke:
        rows,y,ix=rows[:192],y[:192],ix[:192]
    rec=dict(token=token,seed=seed,source=sha(__file__),ix=digest(ix.tolist()),bank=hashes,
             inputs=sha("m24/u56.json"),graphs=[sha("m25/"+k+".py") for k in ("nano","backbone","learn","screen","development")])
    s=session()
    order=np.argsort(list(map(len,rows)),kind="stable")
    a=np.empty_like(y)
    for i in range(0,len(rows),64):
        which=order[i:i+64]
        a[which]=norm(raw(s,[rows[j] for j in which])[0])
        if i%4096==0:
            print("encoding",i+len(which),guard(start))
    out={k:np.empty((len(rows),16),np.int32) for k in ("J2","J3","J4")}
    for i in range(0,len(rows),128):
        for src in (0,1):
            w=np.flatnonzero((ix[i:i+128]>=65536)==src)+i
            if not len(w):
                continue
            ref=y[w]@docs[src].T
            student=a[w]@docs[src].T
            other=y[w]@docs[1-src].T
            out["J2"][w]=top(ref,16)
            out["J4"][w]=top(other,16)
            for j,(p,q) in enumerate(zip(out["J2"][w],top(student,8))):
                joint=list(dict.fromkeys([*p[:8],*q,*p[8:]]))[:16]
                out["J3"][w[j]]=joint
                if j==0:
                    exact=[np.argsort(-v[j],kind="stable")[:16] for v in (ref,student,other)]
                    assert np.array_equal(exact[0],p) and np.array_equal(exact[2],out["J4"][w[j]])
                    assert set(exact[0][:8])|set(exact[1][:8])<=set(joint) and len(set(joint))==16
        if i%4096==0:
            print("mining",i+min(128,len(rows)-i),guard(start))
    errors=1-(a*y).sum(1)
    assert errors.mean()>0
    out["J6"]=np.clip(errors/errors.mean(),.5,2.)
    if not smoke:
        path=OUT/f"mine-{seed}.npz"
        with path.open("xb") as f:
            np.savez(f,**out)
        rec.update(sha=sha(path),seconds=guard(start)[0])
        save(path.with_suffix(".json"),rec)
    return rec,out


def batches(arm,seed,smoke):
    if smoke:
        r,z=mine(seed,True)
    else:
        path=OUT/f"mine-{seed}.npz"
        r=read(path.with_suffix(".json"))
        assert r["sha"]==sha(path) and r["seed"]==seed and r["source"]==sha(__file__)
        assert r["token"]==verify() and r["inputs"]==sha("m24/u56.json")
        assert r["graphs"]==[sha("m25/"+k+".py") for k in ("nano","backbone","learn","screen","development")]
        with np.load(path) as archive:
            z={k:archive[k] for k in archive.files}
    rows,y,ix=cohort(seed)
    if smoke:
        rows,y,ix=rows[:192],y[:192],ix[:192]
    docs,h=bank()
    assert digest(ix.tolist())==r["ix"] and h==r["bank"]
    anchors=np.vstack([d[:256] for d in docs])
    def batch(i,k,device):
        b=slice(i,i+k)
        side=(ix[b]>=65536).astype(int)
        extra=None
        if arm in ("J2","J3","J4"):
            extra=np.stack([docs[int(s)^(arm=="J4")][idx] for s,idx in zip(side,z[arm][b],strict=True)])
        if arm=="J5":
            extra=anchors
        if arm=="J6":
            extra=z[arm][b]
        return tensors(rows[b],device),torch.as_tensor(y[b],device=device),None if extra is None else torch.as_tensor(extra,device=device)
    return batch,r


def loss(arm,q,y,extra):
    d=1-(q*y).sum(1)
    if arm=="J1":
        return d.mean()
    if arm=="J6":
        return (extra*d).mean()
    if arm=="J5":
        err=(q-y)@extra.T
        return d.mean()+100*(err-err.mean(0)).square().mean()
    scores=lambda x:(extra*x[:,None]).sum(2)/.03
    return d.mean()+.1*F.kl_div(F.log_softmax(scores(q),1),F.softmax(scores(y),1),reduction="batchmean")

def build(seed,device):
    torch.manual_seed(seed)
    n=Nano().to(device)
    o=torch.optim.AdamW(n.parameters(),lr=3e-6,weight_decay=0.,foreach=False)
    return n,o


def step(batch,arm,i,k,n,o):
    inputs,y,extra=batch(i,k,next(n.parameters()).device)
    o.zero_grad(set_to_none=True)
    v=loss(arm,n(*inputs),y,extra)
    v.backward()
    g=torch.nn.utils.clip_grad_norm_(n.parameters(),1.,error_if_nonfinite=True,foreach=False)
    o.step()
    return v.item(),g.item()


def smoke(arm):
    start=time.monotonic()
    batch,r=batches(arm,25,True)
    checks=[]
    for k in (32,64):
        gradients=[]
        for device in ("cpu",DEV):
            n,o=build(25,device)
            v=step(batch,arm,0,k,n,o)
            gradients.append(torch.cat([p.grad.detach().cpu().flatten() for p in n.parameters()]).double())
            if device=="cpu":
                del n,o
        rel=float((gradients[1]-gradients[0]).norm()/gradients[0].norm())
        del gradients
        assert rel<.001,rel
        print(arm,k,v,rel,guard(start))
        checks.append([k,v,rel])
        if k==32:
            del n,o
    resume=OUT/f"{arm}-resume.pt"
    with resume.open("xb") as f:
        torch.save((n.state_dict(),o.state_dict()),f)
    step(batch,arm,64,64,n,o)
    sample=batch(128,64,DEV)[0]
    with torch.no_grad():
        ref=n(*sample).cpu()
    del n,o
    n,o=build(25,DEV)
    weights,optimizer=torch.load(resume,weights_only=True,map_location="cpu")
    n.load_state_dict(weights)
    o.load_state_dict(optimizer)
    step(batch,arm,64,64,n,o)
    with torch.no_grad():
        error=float((ref-n(*sample).cpu()).abs().max())
    assert error<1e-5,error
    resume.unlink()
    save(OUT/f"{arm}-smoke.json",dict(source=sha(__file__),arm=arm,checks=checks,error=error))
    print("resumed",arm,error,guard(start))


def fit(arm,seed):
    start=time.monotonic()
    proof=read(OUT/f"{arm}-smoke.json")
    assert proof["source"]==sha(__file__) and proof["arm"]==arm
    batch,r=batches(arm,seed,False)
    n,o=build(seed,DEV)
    rec=dict(arm=arm,seed=seed,smoke=proof,training=r,steps=[],queries={})
    for i in range(0,32768,64):
        v=step(batch,arm,i,64,n,o)
        stats=guard(start)
        if i%2048==0 or i==32704:
            rec["steps"].append([i+64,v,stats])
            print(arm,seed,rec["steps"][-1],flush=True)
    f=OUT/f"{arm}-{seed}.npz"
    with f.with_suffix(".pt").open("xb") as fp:
        torch.save(n.state_dict(),fp)
    rec["checkpoint"]=sha(f.with_suffix(".pt"))
    output={}
    n.eval()
    for task in TASKS:
        _,texts,_,_=data(task)
        output[task]=predict(n,[v.ids for v in TOK.encode_batch(texts)])
        rec["queries"][task]=digest(texts)
    with f.open("xb") as fp:
        np.savez(fp,**output)
    rec.update(predictions=sha(f),source=sha(__file__),resource=guard(start))
    save(f.with_suffix(".json"),rec)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="mine":
        mine(25,False)
    elif action=="score":
        evaluate("scaled",list(ARMS),[25])
    else:
        arm=sys.argv[2]
        assert arm in ARMS
        if action=="smoke":
            smoke(arm)
        else:
            assert action=="fit"
            fit(arm,25)
