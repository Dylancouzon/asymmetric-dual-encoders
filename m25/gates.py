"""Query-dependent learned readouts over the existing transformer."""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from backbone import Nano,OUT,guard
from readout import load,features
from nano import sha,digest,save,read
from learn import TOK
import screen


def pack(f):
    head=torch.tensor(np.hstack([f[k] for k in ("l12","l8","l4")]))
    other=torch.tensor(np.hstack([f[k] for k in ("std","special")]))
    return head,other


class Gate(nn.Module):
    def __init__(self,kind):
        super().__init__()
        ins,mid,out={"G1":(1152,32,3),"G2":(1152,32,1152),"G3":(1024,32,1024),
                     "G4":(1152,128,1024),"G5":(768,128,1024),"G6":(768,128,1024)}[kind]
        self.kind=kind
        self.net=nn.Sequential(nn.Linear(ins,mid),nn.GELU(),nn.Linear(mid,out))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        assert sum(p.numel() for p in self.parameters())<=459328

    def forward(self,head,x,other):
        unit=lambda z:F.normalize(z,dim=-1)
        base=unit(head(x))
        k=self.kind
        u=x
        if k=="G3":
            u=base
        if k=="G5":
            u=other
        if k=="G6":
            a,b,c=x.chunk(3,dim=-1)
            u=torch.cat([a-b,b-c],dim=1)
        v=self.net(F.layer_norm(u,(u.shape[-1],)))
        if k in ("G1","G2","G3"):
            w=1+.25*v.tanh()
            if k=="G1":
                w=w.repeat_interleave(384,dim=1)
            return unit(base*w) if k=="G3" else unit(head(x*w))
        return unit(base+.01*v)


def pilot(arm,seed,head,inputs,y,smoke):
    t=time.monotonic()
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    ix=np.r_[rng.choice(8192,4096,replace=False),8192+rng.choice(8192,4096,replace=False)]
    x,other=inputs
    gate=Gate(arm)
    opt=torch.optim.AdamW(gate.parameters(),lr=.001,weight_decay=0.)
    with torch.no_grad():
        q=gate(head,x[:64],other[:64])
        assert (q-F.normalize(head(x[:64]))).abs().max()<1e-6
    losses=[]
    for epoch in range(2):
        for j,batch in enumerate(np.split(rng.permutation(ix),64)):
            if smoke:
                if j>1:
                    break
                batch=batch[:64*(j+1)]
            opt.zero_grad(set_to_none=True)
            v=gate(head,x[batch],other[batch])
            loss=1-(v*y[batch]).sum(1).mean()
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            if j==0 or j==63 or smoke:
                losses.append([epoch,j,len(batch),loss.item()])
                guard(t)
    with torch.no_grad():
        s=slice(16384,None)
        q=gate(head,x[s],other[s]).double()
        base=F.normalize(head(x[s])).double()
        gold=y[s].double()
        anchors=y[np.r_[0:512,8192:8704]].double()
        delta=((q-base)*gold).sum(1)
        err=(((q-gold)@anchors.T).square()-((base-gold)@anchors.T).square()).mean(1)
        cos,mse=([float(z.mean()) for z in v.chunk(2)] for v in (delta,err))
    rec=dict(seed=seed,ix=digest(ix.tolist()),cosine=cos,anchor=mse,steps=losses,
             eligible=min(cos)>0 and max(mse)<0,params=sum(p.numel() for p in gate.parameters()),resources=guard(t))
    print(arm,seed,cos,mse,rec["eligible"],flush=True)
    return gate,rec


def fit(smoke):
    f,target,_=load()
    head=Nano().head.requires_grad_(False)
    inp=pack(f)
    y=torch.tensor(target)
    results=dict(source=sha(__file__),features=sha(OUT/"features.json"),runs={})
    for i in range(1,7):
        k=f"G{i}"
        results["runs"][k]=[]
        for seed in (25,26,27):
            gate,r=pilot(k,seed,head,inp,y,smoke)
            if not smoke:
                path=OUT/f"{k}-{seed}.pt"
                with path.open("xb") as h:
                    torch.save(gate.state_dict(),h)
                r["state"]=sha(path)
            results["runs"][k].append(r)
            if smoke or (seed==25 and not r["eligible"]):
                break
    if not smoke:
        save(OUT/"gates.json",results)


@torch.no_grad()
def generate(z,run,texts):
    net=Nano().eval()
    rows=[v.ids for v in TOK.encode_batch(texts)]
    items=[features(net,rows[i:i+32]) for i in range(0,len(rows),32)]
    x,o=pack({k:np.vstack([r[k] for r in items]) for k in items[0]})
    np.testing.assert_allclose(F.normalize(net.head(x)).numpy(),z["x"],atol=1e-5)
    for k,reps in run.items():
        if len(reps)==1:
            assert not reps[0]["eligible"]
            continue
        assert reps[0]["eligible"] and [r["seed"] for r in reps]==[25,26,27]
        for r in reps:
            path=OUT/f"{k}-{r['seed']}.pt"
            assert sha(path)==r["state"]
            gate=Gate(k)
            gate.load_state_dict(torch.load(path,weights_only=True))
            yield k,r["seed"],gate(net.head,x,o).numpy()


if __name__=="__main__":
    if sys.argv[1]=="score":
        results=read(OUT/"gates.json")
        assert results["source"]==sha(__file__)
        if any(len(a)==3 for a in results["runs"].values()):
            screen.evaluate("gated",results,results["runs"],generate)
    else:
        fit(sys.argv[1]=="smoke")
