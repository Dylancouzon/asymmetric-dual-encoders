"""Single-vector token pooling. No development statistics enter fitting."""
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ranking import inputs,objective
from backbone import OUT,guard
from nano import session,digest,sha,read,save
from learn import TOK
import screen

PIECE=np.array([TOK.id_to_token(i).startswith("##") for i in range(30522)])
KINDS=[f"K{i}" for i in range(1,9)]


def contextual(rows,s):
    width=max(map(len,rows))
    mask=np.arange(width)[None,:]<np.array(list(map(len,rows)))[:,None]
    ids=np.zeros(mask.shape,np.int64)
    ids[mask]=np.concatenate(rows)
    h=s.run(None,{"input_ids":ids,"attention_mask":mask.astype(np.int64)})[0]
    assert h.shape==(*ids.shape,1024) and np.isfinite(h).all()
    return [arr[m] for arr,m in zip(h,mask,strict=True)]


def tensors(rows,h):
    width=max(map(len,rows))
    mask=np.arange(width)[None,:]<np.array(list(map(len,rows)))[:,None]
    ids=np.zeros(mask.shape,np.int64)
    ids[mask]=np.concatenate(rows)
    pieces=np.ones(mask.shape,np.float32)
    for i,row in enumerate(rows):
        start=~PIECE[row]
        start[0]=True
        start[1]=True
        start[-1]=True
        groups=np.cumsum(start)
        pieces[i,:len(row)]=1./np.bincount(groups)[groups]
        assert np.isclose(pieces[i,:len(row)].sum(),start.sum())
    block=np.zeros((*ids.shape,1024),np.float32)
    block[mask]=np.vstack(h)
    return [torch.from_numpy(x) for x in (ids,mask,block,pieces)]


class Pool(nn.Module):
    def __init__(self,kind,weights):
        super().__init__()
        self.k=kind
        if kind=="K2":
            self.register_buffer("idf",torch.tensor(weights,dtype=torch.float32))
        if kind=="K8":
            self.logit=nn.Embedding(30522,1)
            nn.init.zeros_(self.logit.weight)
        if kind in ("K4","K5","K6","K7"):
            self.logit=nn.Sequential(nn.Linear(2048,32),nn.GELU(),nn.Linear(32,1)) if kind=="K6" else nn.Sequential(nn.Linear(1024,1))
            nn.init.zeros_(self.logit[-1].weight)
            nn.init.zeros_(self.logit[-1].bias)

    def forward(self,ids,mask,h,pieces):
        w=mask.float()
        base=(h*w[:,:,None]).sum(1)
        x=F.normalize(h,dim=2)
        mean=F.normalize(base)[:,None]
        if self.k in ("K1","K7"):
            w=w*pieces
        if self.k=="K2":
            w=w*self.idf[ids]
        if self.k=="K3":
            w=w*(1+.5*(1-(x*mean).sum(2)))
        if hasattr(self,"logit"):
            if self.k=="K6":
                x=torch.cat((x-mean,x*mean),dim=2)
            z=self.logit(ids if self.k=="K8" else x).squeeze(-1)
            w=w*(1+.5*z.tanh())
        return F.normalize((h*w[:,:,None]).sum(1))


def train(smoke):
    start=time.monotonic()
    rows,y,d,bank=inputs(25)
    s=session()
    if smoke:
        rows=rows[:128]
    h=[]
    counts=np.zeros(30522)
    for i in range(0,len(rows),64):
        h.extend(contextual(rows[i:i+64],s))
        if i%2048==0:
            print("encoded",i+64,guard(start))
    for row in rows:
        counts[np.unique(row)]+=1
    idf=np.log((1+len(rows))/(1+counts))+1
    idf=np.sqrt(idf/np.median(idf))
    idf[101:103]=1
    r=dict(source=sha(__file__),model=sha("work/m25/nano/model.onnx"),bank=bank["bank"],
           piece=digest(PIECE.tolist()),arms={})
    assert r["model"]==read("m25/baseline.json")["files"]["model.onnx"]
    for name in KINDS:
        stamp=time.monotonic()
        torch.manual_seed(25)
        rng=np.random.default_rng(25)
        gate=Pool(name,idf)
        params=sum(p.numel() for p in gate.parameters())+sum(t.numel() for t in gate.buffers())
        if name in ("K1","K7"):
            params+=len(PIECE)
        assert 34540672+params<=35000000
        item=dict(params=params,losses=[])
        if hasattr(gate,"logit"):
            opt=torch.optim.AdamW(gate.parameters(),lr=.001,weight_decay=0.)
            for epoch in range(2):
                for j,b in enumerate(rng.permutation(len(rows)).reshape(-1,64)):
                    if smoke and j==0:
                        b=b[:32]
                    args=tensors([rows[i] for i in b],[h[i] for i in b])
                    q=gate(*args)
                    t=torch.tensor(y[b])
                    docs=torch.tensor(d[b])
                    value=objective("D1",q,t,docs)
                    if name!="K4":
                        value=value+.05*objective("D5",q,t,docs)+.1*objective("D4",q,t,docs)
                    assert torch.isfinite(value)
                    opt.zero_grad(set_to_none=True)
                    value.backward()
                    opt.step()
                    if j%64==0:
                        item["losses"].append([epoch,j,value.item()])
                        guard(stamp)
        if not smoke:
            path=OUT/f"{name}.pt"
            with path.open("xb") as file:
                torch.save(gate.state_dict(),file)
            item["weights"]=sha(path)
        r["arms"][name]=item
        print(name,item,guard(stamp))
    if not smoke:
        save(OUT/"pool.json",r)


@torch.no_grad()
def generate(z,r,texts):
    rows=[a.ids for a in TOK.encode_batch(texts)]
    session_=session()
    inputs=[tensors(rows[i:i+32],contextual(rows[i:i+32],session_)) for i in range(0,len(rows),32)]
    def apply(gate):
        return torch.cat([gate(*args) for args in inputs]).numpy()
    np.testing.assert_allclose(apply(Pool("base",None)),z["x"],atol=1e-5)
    for name,item in r["arms"].items():
        path=OUT/f"{name}.pt"
        assert sha(path)==item["weights"]
        gate=Pool(name,np.ones(30522))
        gate.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        q=apply(gate)
        assert q.shape==(1024,1024)
        yield name,0 if name in ("K1","K3") else 25,q


if __name__=="__main__":
    if sys.argv[1]=="score":
        r=read(OUT/"pool.json")
        assert r["source"]==sha(__file__) and list(r["arms"])==KINDS
        screen.evaluate("pooling",r,r,generate)
    else:
        train(sys.argv[1]=="smoke")
