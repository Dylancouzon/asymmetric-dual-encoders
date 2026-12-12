"""Small fixed document preference pilots. Use only the authenticated training bank."""
import sys
import time
import hashlib
import torch
from torch.nn import functional as F
import numpy as np
from nano import sha,read,save,digest,fit_inputs
from backbone import Nano,OUT,tensors,guard
from learn import TOK,TASKS,data


def objective(arm,q,y,d):
    clean=1-(q*y).sum(1).mean()
    if arm=="D1":
        return clean
    a=(q[:,None]*d).sum(-1)
    b=(y[:,None]*d).sum(-1)
    if arm in ("D2","D3","D4"):
        a,b=a[:,:16],b[:,:16]
        if arm=="D4":
            return F.kl_div(F.log_softmax(a/.03,dim=1),F.softmax(b/.03,dim=1),reduction="batchmean")
        a=a-a.mean(1,keepdim=True)
        b=b-b.mean(1,keepdim=True)
        if arm=="D2":
            return (a-b).square().mean()
        return 1-F.cosine_similarity(a,b).mean()
    loss=F.softplus((a[:,-1]-a[:,0])/.03)
    if arm=="D5":
        return loss.mean()
    assert arm in ("D6","D7","D8")
    if arm!="D6":
        loss=loss*((b[:,0]>b[:,-1])==(arm=="D7"))
    return clean+.05*loss.mean()


def inputs(seed):
    f=OUT/f"bank-{seed}.npz"
    r=read(f.with_suffix(".json"))
    assert r["seed"]==seed and r["bank"]==sha(f) and r["source"]==sha("m25/preferences.py")
    assert r["inputs"]==sha("m24/u56.json") and r["exclusion"]==sha("m25/extra.py")
    ids,ptr,mats=fit_inputs()
    with np.load(f) as z:
        ix,y,d=z["ix"],z["teacher"],z["docs"]
    assert len(set(ix))==8192 and d.shape==(8192,17,1024)
    assert np.array_equal(y,np.stack([mats[i//4096][i%4096] for i in ix]))
    return [ids[ptr[i]:ptr[i+1]] for i in ix],y,d,r


def run(arm,seed,device,smoke=False):
    start=time.monotonic()
    torch.manual_seed(seed)
    assert device in ("cpu","mps")
    assert read(OUT/"parity.json")["source"]==sha("m25/backbone.py")
    rows,y,d,r=inputs(seed)
    n=Nano().to(device)
    opt=torch.optim.AdamW(n.parameters(),lr=3e-6,weight_decay=0.,foreach=False)
    rec=dict(arm=arm,seed=seed,source=sha(__file__),bank=r,device=device,steps=[],queries={},
             backbone=sha("m25/backbone.py"),helpers=sha("m25/learn.py"))
    for i in range(0,len(rows),64):
        k=32 if smoke and not i else 64
        opt.zero_grad(set_to_none=True)
        q=n(*tensors(rows[i:i+k],device))
        a=torch.as_tensor(y[i:i+k],device=device)
        b=torch.as_tensor(d[i:i+k],device=device)
        if smoke:
            for j in range(1,9):
                v=objective(f"D{j}",q,a,b)
                g=torch.autograd.grad(v,q,retain_graph=True)[0]
                assert torch.isfinite(g).all() and g.norm()>0
                if j<=4:
                    assert abs(objective(f"D{j}",a,a,b).item())<1e-5
        loss=objective(arm,q,a,b)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(n.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        stats=guard(start)
        if i%1024==0 or i==8128 or smoke:
            step=[i+k,loss.item(),grad.item(),stats]
            print(arm,seed,step,flush=True)
            rec["steps"].append(step)
        if smoke and i:
            return
    n.eval()
    output={}
    with torch.no_grad():
        for task in TASKS:
            _,texts,_,_=data(task)
            ids=[e.ids for e in TOK.encode_batch(texts)]
            output[task]=np.vstack([n(*tensors(ids[i:i+32],device)).cpu().numpy() for i in range(0,len(ids),32)])
            rec["queries"][task]=digest(texts)
    path=OUT/f"{arm}-{seed}.npz"
    with path.open("xb") as f:
        np.savez(f,**output)
    rec.update(predictions=sha(path),resources=guard(start),
               weights=hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in n.parameters())).hexdigest())
    save(path.with_suffix(".json"),rec)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3],"smoke" in sys.argv)
