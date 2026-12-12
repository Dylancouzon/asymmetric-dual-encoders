"""I pilots, using only previously authenticated training positives and negatives."""
import hashlib
import math
import random
import sys
import time
import torch
from torch.nn import functional as F
import numpy as np
from backbone import OUT,guard,tensors,Nano
from ranking import inputs,objective
from learn import DEV,TOK,TASKS,data,edit,predict
from nano import digest,sha,save,read


def loss(arm,q,y,d,doc):
    views=q.shape[1]
    a=q.flatten(0,1)
    t=y.repeat_interleave(views,0)
    bank=d.repeat_interleave(views,0)
    value=objective("D1",a,t,bank)
    if arm in ("I2","I4","I5","I6"):
        value=value+.05*objective("D5",a,t,bank)
    if arm in ("I5","I6"):
        value=value+.1*objective("D4",a,t,bank)
    if arm in ("I3","I4"):
        ix=torch.arange(q.shape[0],device=q.device).repeat_interleave(views)
        keys=doc.repeat_interleave(views)
        same=ix[:,None]==ix[None,:]
        diag=torch.eye(len(a),dtype=torch.bool,device=q.device)
        pos=same&~diag
        valid=(keys[:,None]!=keys[None,:])|pos
        scores=(a@a.T/.07).masked_fill(~valid,-1e4)
        logp=F.log_softmax(scores,dim=1)
        value=value-.02*(pos*logp).sum()/(len(a)*(views-1))
    return value


def scalar(arm,q,y,d,doc):
    total=0.
    count=q.shape[1]
    flat=q.reshape(-1,1024)
    for j,v in enumerate(flat):
        i=j//count
        total+=1-v@y[i]
        if arm in ("I2","I4","I5","I6"):
            total+=.05*np.logaddexp(0,(d[i,-1]-d[i,0])@v/.03)
        if arm in ("I5","I6"):
            def logprob(x):
                return x-np.logaddexp.reduce(x)
            student,teacher=[logprob(d[i,:16]@z/.03) for z in (v,y[i])]
            total+=.1*np.exp(teacher)@(teacher-student)
        if arm in ("I3","I4"):
            scores=flat@v/.07
            valid=[k for k in range(len(flat)) if k!=j and (k//count==i or doc[k//count]!=doc[i])]
            partners=[k for k in valid if k//count==i]
            total+=.02*(np.logaddexp.reduce(scores[valid])-np.mean(scores[partners]))
    return total/len(flat)


def cohort(seed):
    rows,y,d,r=inputs(seed)
    groups={}
    doc=[groups.setdefault((int(i>=65536),v.tobytes()),len(groups)) for i,v in zip(np.load(OUT/f"bank-{seed}.npz")["ix"],d[:,0],strict=True)]
    rng=random.Random(seed)
    views=[[x.tolist(),edit(x,"char",rng),edit(x,"split",rng)] for x in rows]
    changes=[sum(x[0]!=x[j] for x in views) for j in (1,2)]
    return views,y,d,np.asarray(doc),dict(bank=r["bank"],views=digest(views),groups=digest(doc),changes=changes)


def smoke():
    start=time.monotonic()
    views,y,d,doc,meta=cohort(25)
    for k in (8,32):
        rows=[r for group in views[:k] for r in group]
        net=Nano()
        q=net(*tensors(rows)).view(k,3,-1)
        doc[1]=doc[0]
        for j in range(1,7):
            arm=f"I{j}"
            v=q[:,:1] if j==5 else q
            args=(v,*[torch.tensor(u[:k]) for u in (y,d,doc)])
            z=loss(arm,*args)
            ref=scalar(arm,*(u.detach().numpy().astype(float) for u in args))
            assert abs(ref-z.item())<1e-5,(j,ref,z.item())
            g=torch.autograd.grad(z,v,retain_graph=True)[0]
            assert g.isfinite().all() and g.norm()>0
        z.backward()
        torch.optim.AdamW(net.parameters(),lr=3e-6,weight_decay=0.).step()
        print(k,z.item(),ref,guard(start),flush=True)
    print(meta["changes"])


def fit(arm,seed):
    t=time.monotonic()
    assert arm in [f"I{j}" for j in range(1,7)]
    if seed!=25:
        assert arm=="I5" and seed in (26,27)
        report=read("m25/sources_decision.json")
        assert report["input"]==sha("m25/sources.json") and report["arms"]["M6"]["refit"]
        assert read("m25/sources.json")["arms"]["M6"]["macro"][0]>=.002
    torch.manual_seed(seed)
    views,y,d,doc,r=cohort(seed)
    net=Nano().to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=3e-6,weight_decay=0.,foreach=False)
    r.update(arm=arm,seed=seed,source=sha(__file__),inputs=sha("m25/ranking.py"),steps=[],queries={})
    def diagnose():
        v=predict(net,[u[0] for u in views])
        return dict(cosine=float((v*y).sum(1).mean()),margin=float((v*(d[:,0]-d[:,-1])).sum(1).mean()))
    r["before"]=diagnose()
    for i in range(0,len(views),32):
        k=1 if arm=="I5" else 3
        rows=[row for g in views[i:i+32] for row in g[:k]]
        opt.zero_grad(set_to_none=True)
        q=net(*tensors(rows,DEV)).view(32,k,-1)
        z=loss(arm,q,*[torch.as_tensor(u[i:i+32],device=DEV) for u in (y,d,doc)])
        z.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        stats=guard(t)
        if i%1024==0 or i==8160:
            r["steps"].append([i+32,z.item(),grad.item(),stats])
            print(arm,r["steps"][-1],flush=True)
    r["after"]=diagnose()
    output={}
    for task in TASKS:
        _,texts,_,_=data(task)
        output[task]=predict(net,[v.ids for v in TOK.encode_batch(texts)])
        r["queries"][task]=digest(texts)
    f=OUT/f"{arm}-{seed}.npz"
    with f.open("xb") as h:
        np.savez(h,**output)
    with f.with_suffix(".pt").open("xb") as h:
        torch.save(net.cpu().state_dict(),h)
    r.update(predictions=sha(f),checkpoint=sha(f.with_suffix(".pt")),resource=guard(t))
    save(f.with_suffix(".json"),r)


if __name__=="__main__":
    if sys.argv[1]=="smoke":
        smoke()
    elif sys.argv[1]=="score":
        from learn import evaluate
        evaluate("multiview",[f"I{i}" for i in range(1,7)],[25])
    else:
        fit(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 25)
