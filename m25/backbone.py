"""Trainable view of the released ONNX graph. No network or source checkpoints."""
import os
import time
import shutil
import math
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
import psutil
import torch
from torch import nn
from torch.nn import functional as F

from nano import ROOT,BASE,read,save,sha,digest,package,session,raw,norm,fit_inputs
from eligible import verify

OUT = ROOT/"r2"
torch.set_num_threads(3)


def guard(start,cap=600):
    mps = torch.mps.driver_allocated_memory() if torch.backends.mps.is_available() else 0
    elapsed = time.monotonic()-start
    free = shutil.disk_usage(OUT).free
    mem = psutil.virtual_memory().available
    if max(elapsed/cap,mps/(9*2**30),8*2**30/free,2*2**30/mem,os.getloadavg()[0]/20)>1:
        raise RuntimeError((elapsed,mps,free,mem,os.getloadavg()))
    return [round(elapsed,2),mps,mem,free]


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(384,1152)
        self.attn = nn.Linear(384,384)
        self.ln1 = nn.LayerNorm(384,eps=1e-12)
        self.fc = nn.Linear(384,1536)
        self.proj = nn.Linear(1536,384)
        self.ln2 = nn.LayerNorm(384,eps=1e-12)

    def forward(self,x,mask):
        n,l,_ = x.shape
        q,k,v = self.qkv(x).view(n,l,3,12,32).permute(2,0,3,1,4).unbind(0)
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None,None,:],dropout_p=0.)
        y = y.transpose(1,2).reshape(n,l,384)
        x = self.ln1(x+self.attn(y))
        return self.ln2(x+self.proj(F.gelu(self.fc(x))))


class Nano(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(30522,384)
        self.pos = nn.Embedding(512,384)
        self.types = nn.Embedding(2,384)
        self.ln = nn.LayerNorm(384,eps=1e-12)
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.head = nn.Linear(1152,1024)
        self.restore()

    @torch.no_grad()
    def restore(self):
        assert sha(BASE/"model.onnx")==read("m25/baseline.json")["files"]["model.onnx"]
        graph = onnx.load(BASE/"model.onnx").graph
        a = {v.name:torch.from_numpy(numpy_helper.to_array(v).copy()) for v in graph.initializer}
        names = {n.name:n.input[1] for n in graph.node if n.op_type=="MatMul"}
        def take(name):
            return a.pop("inner."+name)
        def ln(module,name):
            module.weight.copy_(take(name+".weight"))
            module.bias.copy_(take(name+".bias"))
        for m,k in ((self.words,"word"),(self.pos,"position"),(self.types,"token_type")):
            m.weight.copy_(take("backbone.embeddings."+k+"_embeddings.weight"))
        ln(self.ln,"backbone.embeddings.LayerNorm")
        for i,layer in enumerate(self.blocks):
            key = f"backbone.encoder.layer.{i}."
            def linear(module,paths):
                w = [a.pop(names[f"/backbone/encoder/layer.{i}/"+p.replace(".","/")+"/MatMul"]).T for p in paths]
                module.weight.copy_(torch.cat(w))
                module.bias.copy_(torch.cat([take(key+p+".bias") for p in paths]))
            linear(layer.qkv,["attention.self."+k for k in ("query","key","value")])
            linear(layer.attn,["attention.output.dense"])
            ln(layer.ln1,key+"attention.output.LayerNorm")
            linear(layer.fc,["intermediate.dense"])
            linear(layer.proj,["output.dense"])
            ln(layer.ln2,key+"output.LayerNorm")
        self.head.weight.copy_(a.pop(names["/head/MatMul"]).T)
        self.head.bias.copy_(take("head.bias"))
        assert not a, list(a)

    def states(self,ids,mask):
        x = self.ln(self.words(ids)+self.types.weight[0]+self.pos.weight[:ids.shape[1]])
        hidden = [x]
        for block in self.blocks:
            x = block(x,mask)
            hidden.append(x)
        return hidden

    def forward(self,ids,mask):
        h = self.states(ids,mask)
        out = self.head(torch.cat([h[i] for i in (12,8,4)],dim=-1))
        return F.normalize((out*mask.unsqueeze(-1)).sum(1),dim=-1)


def tensors(rows,device="cpu"):
    n = max(map(len,rows))
    assert 2<=n<=512
    arr = np.zeros((len(rows),n),dtype="int64")
    mask = np.arange(n)[None,:]<np.array(list(map(len,rows)))[:,None]
    arr[mask] = np.concatenate(rows)
    return torch.as_tensor(arr,device=device),torch.as_tensor(mask,device=device)


def split():
    ids,ptr,mats = fit_inputs()
    rng = np.random.default_rng(251213)
    a,b = rng.permutation(65536),rng.permutation(65536)+65536
    ix = np.concatenate([a[:8192],b[:8192],a[8192:10240],b[8192:10240]])
    assert len(set(ix))==20480
    return [ids[ptr[i]:ptr[i+1]] for i in ix],np.stack([mats[i//4096][i%4096] for i in ix]),ix


@torch.no_grad()
def parity():
    start = time.monotonic()
    token = verify()
    teacher_rows,_,_ = split()
    s = session()
    m = Nano().eval()
    rec = dict(source=sha(__file__),tokenizer=token,torch=torch.__version__,
               parameters=sum(p.numel() for p in m.parameters()),checks={})
    assert rec["parameters"]==read("m25/baseline.json")["graph_initializers"]
    for device in ("cpu","mps"):
        m = m.to(device)
        checks = []
        for rows in ([[101,102]],teacher_rows[:8],teacher_rows[:32],teacher_rows[:64],
                     [[101]+[2054]*(k-2)+[102] for k in (3,511,512)]):
            ref = norm(raw(s,rows)[0])
            y = m(*tensors(rows,device)).cpu().numpy()
            err = float(abs(y-ref).max())
            cos = float((norm(y.astype(float))*norm(ref.astype(float))).sum(1).min())
            assert err<1e-5 and cos>.9999,(device,err,cos)
            checks.append(dict(count=len(rows),width=max(map(len,rows)),error=err,cosine=cos))
            print(device,checks[-1],guard(start),flush=True)
        rec["checks"][device]=checks
    save(OUT/"parity.json",rec)


if __name__=="__main__":
    parity()
