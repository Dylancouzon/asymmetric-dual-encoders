"""Reproduce and export a fixed engineering diagnostic without changing graph structure."""
import hashlib
import math
import shutil
import time
import sys
import numpy as np
import torch
import onnx
from onnx import numpy_helper
from learn import OUT,ROOT,BASE,TOK,batches,build,step,guard,sha,read,save,DEV,tensors
from nano import package,model,session,raw,norm


def replay(arm,seed):
    start=time.monotonic()
    r=read(OUT/f"{arm}-{seed}.json")
    torch.manual_seed(seed)
    rows,y,m=batches(arm,seed)
    assert all(r[k]==v for k,v in m.items())
    n,p,o=build(arm)
    for i in range(0,len(rows),64):
        pair=step(n,p,o,rows[i:i+64],y[i:i+64])
        if i%1024==0:
            print(i+64,pair,guard(start),flush=True)
    n=n.cpu().eval()
    h=hashlib.sha256(b"".join(v.detach().numpy().tobytes() for v in n.parameters())).hexdigest()
    assert h==r["weights"],(h,r["weights"])
    return n,h


@torch.no_grad()
def export(n,path):
    assert package()==read("m25/baseline.json")["files"]
    graph=onnx.load(BASE/"model.onnx")
    init={p.name:p for p in graph.graph.initializer}
    keys={node.name:node.input[1] for node in graph.graph.node if node.op_type=="MatMul"}
    def put(key,t):
        target=init.pop(key)
        assert list(t.shape)==list(target.dims) and t.dtype==torch.float32 and torch.isfinite(t).all()
        target.CopyFrom(numpy_helper.from_array(t.contiguous().numpy(),name=key))
    def layer(key,m):
        put("inner."+key+".weight",m.weight)
        put("inner."+key+".bias",m.bias)
    for name,m in (("word",n.words),("position",n.pos),("token_type",n.types)):
        put(f"inner.backbone.embeddings.{name}_embeddings.weight",m.weight)
    layer("backbone.embeddings.LayerNorm",n.ln)
    for i,m in enumerate(n.blocks):
        prefix=f"backbone.encoder.layer.{i}."
        def linear(names,mod):
            for name,w,b in zip(names,mod.weight.chunk(len(names)),mod.bias.chunk(len(names)),strict=True):
                put(keys[f"/backbone/encoder/layer.{i}/"+name.replace(".","/")+"/MatMul"],w.T)
                put("inner."+prefix+name+".bias",b)
        linear(["attention.self."+k for k in ("query","key","value")],m.qkv)
        linear(["attention.output.dense"],m.attn)
        layer(prefix+"attention.output.LayerNorm",m.ln1)
        linear(["intermediate.dense"],m.fc)
        linear(["output.dense"],m.proj)
        layer(prefix+"output.LayerNorm",m.ln2)
    put(keys["/head/MatMul"],n.head.weight.T)
    put("inner.head.bias",n.head.bias)
    assert not init
    onnx.checker.check_model(graph)
    path.mkdir()
    for key in read("m25/baseline.json")["files"]:
        if key!="model.onnx":
            shutil.copyfile(BASE/key,path/key)
    onnx.save(graph,path/"model.onnx")
    total=sum(math.prod(x.dims) for x in graph.graph.initializer)
    assert total==34392832
    return dict(parameters=total,conservative=34540672,files={f.name:sha(f) for f in path.iterdir()},
                size=sum(p.stat().st_size for p in path.iterdir()))


@torch.no_grad()
def check(n,path):
    m,s=model(path),session(path)
    texts=["","example","café 3 ???","river near paris","q1234","東京", "a"]+["word "*(k-2) for k in (511,512,513,600)]
    rows=[TOK.encode(x).ids for x in texts]
    assert list(map(len,rows[-4:]))==[511,512,512,512]
    q=n(*tensors(rows)).numpy()
    ref=norm(raw(s,rows)[0])
    out={}
    for batch in (1,3,len(rows)):
        v=np.stack(list(m.query_embed(texts,batch_size=batch)))
        assert v.dtype==np.float32 and v.shape==(len(rows),1024)
        err=max(float(abs(v-x).max()) for x in (ref,q))
        cosine=float((norm(q.astype(float))*norm(v.astype(float))).sum(1).min())
        unit=float(abs(np.linalg.norm(v,axis=1)-1).max())
        print(batch,err,cosine,unit)
        assert err<=1e-5 and cosine>=.9999 and unit<=1e-5
        out[batch]=dict(error=err,cosine=cosine,norm_error=unit)
    return out


if __name__=="__main__":
    if sys.argv[1]=="smoke":
        from backbone import Nano
        n=Nano().eval()
        path=OUT/"export-smoke"
        rec=export(n,path)
        assert rec["files"]==package()
        check(n,path)
    else:
        assert sys.argv[1]=="C4"
        n,h=replay("C4",25)
        path=ROOT/"C4"
        r=export(n,path)
        r.update(training=sha(OUT/"C4-25.json"),weights=h,source=sha(__file__),parity=check(n,path))
        save(OUT/"export.json",r)
