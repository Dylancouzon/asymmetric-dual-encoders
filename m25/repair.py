"""Denoising and constrained residual adapters. Fixed C4 training edit stream."""
import sys
import time
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from backbone import Nano,tensors,split,guard,OUT
from learn import TOK,batches,diagnostic,diagnostic_scores,predict,TASKS,data,DEV
from nano import sha,save,read,digest,BASE
import screen


class Repair(Nano):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.requires_grad_(False)
        width=384+int(arm in ("H7","H8"))
        if arm in ("H1","H2"):
            self.words.requires_grad_(True)
            if arm=="H2":
                self.blocks[:4].requires_grad_(True)
        elif arm=="H3":
            self.blocks[8:].requires_grad_(True)
        elif arm in ("H4","H5"):
            self.requires_grad_(True)
        else:
            assert arm in ("H6","H7","H8")
            if width==385:
                self.register_buffer("suffix",torch.tensor([TOK.id_to_token(i).startswith("##") for i in range(30522)]))
            self.adapter=nn.Sequential(nn.Linear(width,32),nn.GELU(),nn.Linear(32,384))
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)

    def states(self,ids,mask):
        if not hasattr(self,"adapter"):
            return super().states(ids,mask)
        x=self.ln(self.words(ids)+self.types.weight[0]+self.pos.weight[:ids.shape[1]])
        states=[x]
        for i,block in enumerate(self.blocks):
            x=block(x,mask)
            if i==3:
                if hasattr(self,"suffix"):
                    part=self.suffix[ids]&mask
                    multi=(part|torch.cat([part[:,1:],torch.zeros_like(part[:,:1])],1))&mask
                    a=torch.cat([x,part.unsqueeze(-1).float()],-1)
                    x=x+self.adapter(a)*multi.unsqueeze(-1)
                else:
                    x=x+self.adapter(x)
            states.append(x)
        return states


def training(seed):
    edited,y,meta=batches("C4",seed)
    rows,_,ix=split()
    rng=np.random.default_rng(seed)
    sel=rng.permutation(np.r_[rng.choice(8192,4096,replace=False),8192+rng.choice(8192,4096,replace=False)])
    assert meta["rows"]==digest(ix[sel].tolist())
    clean=[rows[i].tolist() for i in sel]
    intact=np.array([x==z for x,z in zip(clean,edited,strict=True)])
    assert (~intact).sum()==meta["changed"]
    return edited,y,meta,clean,intact


def make(arm,seed,device):
    torch.manual_seed(seed)
    n=Repair(arm).to(device)
    count=34540672+sum(p.numel() for p in n.parameters())-34392832+sum(b.numel() for b in n.buffers())
    assert count<=35000000
    train=[p for p in n.parameters() if p.requires_grad]
    lr=.001 if hasattr(n,"adapter") else (3e-5 if arm=="H1" else 3e-6)
    return n,count,train,torch.optim.AdamW(train,lr=lr,weight_decay=0.,foreach=False)


def objective(arm,q,y,base,intact):
    loss=1-(q*(base if arm=="H5" else y)).sum(1)
    if arm in ("H4","H8"):
        loss=loss+4*intact*(1-(q*base).sum(1))
    return loss.mean()

def compare(arm):
    start=time.monotonic()
    edited,y,_,clean,intact=training(25)
    with torch.no_grad():
        base=Nano()(*tensors(clean[:64])).numpy()
    stats=[]
    for k in (8,64):
        vectors=[]
        for device in ("cpu","mps"):
            net,count,p,opt=make(arm,25,device)
            q=net(*tensors(edited[:k],device))
            loss=objective(arm,q,*[torch.as_tensor(a[:k],device=device) for a in (y,base,intact)])
            loss.backward()
            assert all(t.grad is not None for t in p)
            vectors.append(torch.cat([t.grad.cpu().flatten() for t in p]).double())
            del net,p,opt,loss,q
        a,b=vectors
        rel=((a-b).norm()/a.norm()).item()
        stats.append([k,rel,count])
        print(arm,k,rel,guard(start),flush=True)
        assert rel<.001
        del vectors,a,b
    save(OUT/f"{arm}_grad.json",dict(source=sha(__file__),checks=stats,graph=sha("m25/backbone.py")))


def train(arm,seed):
    start=time.monotonic()
    proof=OUT/f"{arm}_grad.json"
    assert read(proof)["source"]==sha(__file__) and read(proof)["graph"]==sha("m25/backbone.py")
    assert sha(BASE/"tokenizer.json")==read("m25/baseline.json")["files"]["tokenizer.json"]
    edited,y,r,clean,intact=training(seed)
    net,count,p,opt=make(arm,seed,DEV)
    plain=Nano().to(DEV).eval()
    base=predict(plain,clean) if arm in ("H4","H5","H8") else y
    views,target,ids=diagnostic()
    r.update(arm=arm,seed=seed,parameters=count,grad=sha(proof),source=sha(__file__),
             base=diagnostic_scores(plain,views,target),diagnostic=ids,trainable=sum(t.numel() for t in p),steps=[])
    del plain
    for j in range(0,len(edited),64):
        s=slice(j,j+64)
        opt.zero_grad(set_to_none=True)
        q=net(*tensors(edited[s],DEV))
        loss=objective(arm,q,*[torch.as_tensor(a[s],device=DEV) for a in (y,base,intact)])
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(p,1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        stats=guard(start)
        if j%1024==0 or j==8128:
            r["steps"].append([j+64,loss.item(),grad.item(),stats])
            print(arm,seed,r["steps"][-1],flush=True)
    net.eval()
    r["post"]=diagnostic_scores(net,views,target)
    r["deltas"]={k:[a["cosine"]-b["cosine"] for a,b in zip(r["post"][k],r["base"][k])] for k in views}
    r["pilot"]=bool(np.mean(r["deltas"]["sub"])>=.005 and min(r["deltas"]["plain"])>-.0005)
    print(arm,r["deltas"],r["pilot"],flush=True)
    if r["pilot"] or seed!=25:
        path=OUT/f"{arm}-{seed}.pt"
        with path.open("xb") as f:
            torch.save({k:v.cpu() for k,v in net.named_parameters() if v.requires_grad},f)
        r.update(weights=sha(path),queries={})
        output={}
        for task in TASKS:
            _,texts,_,_=data(task)
            output[task]=predict(net,[e.ids for e in TOK.encode_batch(texts)])
            r["queries"][task]=digest(texts)
        path=path.with_suffix(".npz")
        with path.open("xb") as f:
            np.savez(f,**output)
        r["predictions"]=sha(path)
    r["resource"]=guard(start)
    save(OUT/f"{arm}-{seed}.json",r)


if __name__=="__main__":
    if sys.argv[1]=="grad":
        compare(sys.argv[2])
    elif sys.argv[1]=="train":
        train(sys.argv[2],25)
    else:
        assert sys.argv[1]=="score"
        from learn import evaluate
        trials=[read(OUT/f"H{k}-25.json") for k in range(1,9)]
        save(OUT/"repair.json",trials)
        arms=[r["arm"] for r in trials if r["pilot"]]
        if arms:
            evaluate("repair_scores",arms,[25])
