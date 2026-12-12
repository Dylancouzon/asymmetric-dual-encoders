"""B2. Small isolated comparison with the B1 Studio teacher. No vector writes."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import mlx.core as mx
import beir_docs as b

ROOT = Path("work/m24/b1")
TASKS = ("cqadup-wordpress","scidocs")
ARMS = ("mps","mlx32","mlx16")


def sample(task):
    path = ROOT/task
    files = b.source_files(path,b.pinned_corpora()[task])
    ids,texts = next(b.blocks(b.corpus_rows(files,1024),1024))
    shard = path/"parts/shard_00000000.npy"
    info = b.io.read(shard.with_suffix(".json"))
    if info["sha256"]!=b.io.sha(shard) or info["texts"]!=b.digest(texts) or info["ids"]!=b.digest(ids):
        raise ValueError("checkpoint")
    return texts,info["sha256"]


class Stella:
    def __init__(self,folder,dtype):
        weights = mx.load(str(folder/"model.safetensors"))
        self.w = {k[4:]:v.astype(dtype) for k,v in weights.items() if k.startswith("new.") and not k.startswith("new.pooler.")}
        if len(self.w)!=268:
            raise ValueError("backbone")
        self.head = {k:v.astype(mx.float32) for k,v in mx.load(str(folder/"2_Dense_1024/model.safetensors")).items()}
        mx.eval(self.w,self.head)

    def __call__(self,ids,mask):
        w = self.w
        n,s = ids.shape
        def norm(x,name):
            return mx.fast.layer_norm(x,w[name+".weight"],w[name+".bias"],1e-12)
        def linear(x,name):
            return mx.addmm(w[name+".bias"],x,w[name+".weight"].T)
        def rope(x):
            return mx.fast.rope(x,64,traditional=False,base=320000.,scale=2**(-2/64),offset=0)
        m = mx.array(mask.astype(bool))[:,None,None,:]
        x = w["embeddings.word_embeddings.weight"][mx.array(ids.astype(np.int32))]
        x = norm(x+w["embeddings.token_type_embeddings.weight"][0],"embeddings.LayerNorm")
        for i in range(24):
            p = f"encoder.layer.{i}."
            qkv = linear(x,p+"attention.qkv_proj")
            q,k,v = [a.reshape(n,s,16,64).transpose(0,2,1,3) for a in mx.split(qkv,3,axis=-1)]
            a = mx.fast.scaled_dot_product_attention(rope(q),rope(k),v,scale=0.125,mask=m)
            x = norm(x+linear(a.transpose(0,2,1,3).reshape(n,s,1024),p+"attention.o_proj"),p+"attn_ln")
            up,g = mx.split(x@w[p+"mlp.up_gate_proj.weight"].T,2,axis=-1)
            y = up*(g*(1+mx.erf(g*0.7071067811865476))*0.5)
            x = norm(x+linear(y,p+"mlp.down_proj"),p+"mlp_ln")
        mask = m[:,0,0,:,None].astype(mx.float32)
        avg = (x.astype(mx.float32)*mask).sum(axis=1)/mask.sum(axis=1)
        z = mx.addmm(self.head["linear.bias"],avg,self.head["linear.weight"].T)
        return np.array(z/mx.linalg.norm(z,axis=-1,keepdims=True))


def encode(model,tok,texts):
    import teacher
    order,lengths = teacher._order_by_length(tok,texts,512)
    out = np.empty((len(texts),1024),np.float32)
    i = 0
    while i<len(order):
        j = i+1
        while j<len(order) and (j-i+1)*lengths[order[j]]<=8192:
            j+=1
        ix = order[i:j]
        item = tok([texts[k] for k in ix],padding=True,truncation=True,max_length=512,return_tensors="np")
        if item["token_type_ids"].any() or tok.padding_side!="right":
            raise ValueError("token type or padding")
        out[ix] = model(item["input_ids"],item["attention_mask"])
        i = j
    return out


def run():
    start = time.monotonic()
    b.limits(ROOT,start)
    if mx.__version__!="0.32.5" or mx.default_device()!=mx.gpu:
        raise ValueError("MLX device")
    mx.set_cache_limit(2**30)
    mx.set_memory_limit(14*2**30)
    parent,torch,_ = b.load_teacher()
    import teacher
    tok,_ = teacher.load_teacher(dtype=torch.float32,device="mps")
    folder = Path(os.environ["HF_HOME"])/"hub/models--NovaSearch--stella_en_400M_v5/snapshots"/b.io.REV
    models = {"mlx32":Stella(folder,mx.float32),"mlx16":Stella(folder,mx.float16)}
    def log(**d):
        print(json.dumps(d,allow_nan=False),flush=True)
    log(script=b.io.sha(__file__),worker=b.io.sha(b.__file__),pins=b.TEACHER_HASH,
        mlx=mx.__version__,device=mx.device_info()["device_name"],torch=torch.__version__)
    for task in TASKS:
        texts,shard = sample(task)
        log(task=task,shard=shard)
        for n in (64,256,512):
            seq = texts[:n]
            ref = None
            hashes = {}
            for rep in range(1 if n==64 else 2):
                for name in (ARMS[::-1] if rep else ARMS):
                    if time.monotonic()-start>280:
                        raise TimeoutError("B2")
                    b.limits(ROOT,start,torch)
                    tick = time.monotonic()
                    x = parent(seq) if name=="mps" else encode(models[name],tok,seq)
                    sec = time.monotonic()-tick
                    b.validate(x,n,np.float32,1e-5)
                    if ref is None:
                        ref = x.copy()
                    z = x.astype(np.float64)
                    r = ref.astype(np.float64)
                    cos = (z*r).sum(1)/(np.linalg.norm(z,axis=1)*np.linalg.norm(r,axis=1))
                    diff = np.abs(z-r)
                    digest = hashlib.sha256(x).hexdigest()
                    use = b.limits(ROOT,start,torch)
                    peak = mx.get_peak_memory()/2**30
                    if peak+use["driver_gib"]+1>40:
                        raise RuntimeError("memory")
                    log(task=task,n=n,rep=rep,arm=name,sec=sec,rate=n/sec,mincos=float(cos.min()),
                        maxerr=float(diff.max()),different=int((x.astype("f2")!=ref.astype("f2")).any(1).sum()),
                        sha=digest,repeat=hashes.setdefault(name,digest)==digest,mxpeak=peak,limits=use)
                    torch.mps.empty_cache()
                    mx.clear_cache()
                    if name=="mlx32" and cos.min()<.999:
                        raise ValueError("MLX smoke mismatch")


if __name__=="__main__":
    with (ROOT/"worker.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
