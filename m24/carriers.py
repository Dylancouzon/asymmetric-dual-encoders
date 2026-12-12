"""U39. Paired lexical substitutions into screened natural questions."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from dict_worker import sha,teacher

OUT = Path("work/m24/carriers")
SEED = 20261217
SIZE = 12
PASSES = 16


def draw(n,m,rng):
    if n%SIZE or m<n//SIZE:
        raise ValueError("group counts")
    return rng.permutation(n).astype("i4"),rng.choice(m,n//SIZE,replace=False).astype("i4")


def add(total,order,values):
    # order stores the lexical row per occurrence, including the randomized query order.
    if values.shape!=total.shape or len(order)!=len(total):
        raise ValueError("shape")
    n = len(order)
    factor = (n-1)/n*SIZE/(SIZE-1)
    for i in range(0,n,3072):
        part = values[i:i+3072]
        x = part.reshape(-1,SIZE,part.shape[1])
        y = (x-x.mean(1,keepdims=True))*np.float32(factor)
        total[order[i:i+len(part)]] += y.reshape(part.shape)


def smoke():
    rng = np.random.default_rng(SEED)
    n = 3108
    order,select = draw(n,n,rng)
    x = rng.normal(size=(n,32)).astype("f")
    z = x+np.repeat(rng.normal(size=(len(select),32)),SIZE,0)
    a,b = np.zeros_like(x),np.zeros_like(x)
    add(a,order,x)
    add(b,order,z.astype("f"))
    np.testing.assert_allclose(a,b,atol=1.e-6)
    np.testing.assert_array_equal(np.sort(order),np.arange(n))
    print("matched background cancellation checked",flush=True)


def prepare():
    from blocks import tokenize
    from dict_inputs import split
    from prepare import REV
    from rank_loss import compact_design
    from role_inputs import training,source,OUT as ROLES
    from wide_repeat import FIRST,source as reference
    from word_check import Frozen
    smoke()
    start = time.monotonic()
    ref = reference()
    f = Frozen()
    texts,_ = source()
    _,_,info = training()
    if info!=ref["penalty"]["source"]:
        raise ValueError("training")
    with np.load(ROLES/"bags.npz") as g:
        keep = g["keep"]
    with np.load(FIRST/"wide_inputs.npz") as g:
        idx,ptr,ids = g["idx"],g["ptr"],g["ids"]
    tok = tokenize()
    cont = [tok.id_to_token(k).startswith("##") for k in range(30522)]
    norms = np.linalg.norm(f.w,axis=1)
    eligible = set(idx.tolist())
    words = {tuple(ids[i:j].tolist()):int(k) for k,i,j in zip(idx,ptr[:-1],ptr[1:],strict=True)}
    bags,pre,post,owners = [],[],[],[]
    for i in range(0,len(keep),4096):
        batch = [texts[j] for j in keep[i:i+4096]]
        for j,(a,b) in enumerate(zip(tok.encode_batch_fast(batch),f.tok.encode_batch_fast(batch),strict=True)):
            if len(a.ids)>22:
                continue
            groups = split(a.ids,cont)
            if not 5<=len(groups)<=12:
                continue
            row = [g[0] if len(g)==1 else words.get(g,-1) for g in groups]
            if row!=b.ids[1:-1] or min(row)<0:
                continue
            choices = [k for k in range(1,len(row)-1) if row[k] in eligible and row.count(row[k])==1]
            if not choices:
                continue
            slot = max(choices,key=lambda k:norms[row[k]])
            bags.append([101]+row[:slot]+row[slot+1:]+[102])
            pre.append(sum(groups[:slot],()))
            post.append(sum(groups[slot+1:],()))
            owners.append(int(keep[i+j]))
        if i%65536==0:
            print("carriers",i,len(bags),time.monotonic()-start,flush=True)
    m,n = len(bags),len(idx)
    rng = np.random.default_rng(SEED)
    print("eligible",m,n,flush=True)
    OUT.mkdir(exist_ok=False)
    total = np.zeros((2,n,1024),"f")
    values = np.empty((n,1024),"f")
    lengths,perms,selected = [],[],[]
    collisions = 0
    for j in range(PASSES):
        order,sel = draw(n,m,rng)
        selected.append(sel)
        perms.append(order)
        batch = [bags[k] for k in sel]
        a = compact_design(batch,len(f.w))
        back = a@f.w
        r = np.repeat(np.arange(len(sel)),SIZE)
        count = np.asarray(a[r,idx[order]]).ravel()
        diff = np.sqrt(count*count+1)-count
        collisions += int((count>0).sum())
        for pos in range(0,n,3072):
            s = slice(pos,pos+3072)
            values[s] = back[r[s]]+diff[s,None]*f.w[idx[order[s]]]
        compare = np.unique(np.r_[0,1,11,12,n-1,np.flatnonzero(count>0)[:16]])
        test = [batch[r[k]]+[int(idx[order[k]])] for k in compare]
        np.testing.assert_allclose(compact_design(test,len(f.w))@f.w,values[compare],atol=4.e-6)
        lengths.append(np.linalg.norm(values,axis=1))
        add(total[j//8],order,values)
        if j<2 or j%4==3:
            print("pass",j+1,collisions,time.monotonic()-start,flush=True)
    arrays = {}
    for name,seq in (("pre",pre),("post",post)):
        arrays[name] = np.concatenate(seq).astype("i4")
        arrays[name+"_ptr"] = np.cumsum([0]+list(map(len,seq)),dtype="i4")
    with (OUT/"carrier_inputs.npz").open("xb") as f:
        np.savez_compressed(f,idx=idx,ptr=ptr,ids=ids,lengths=np.stack(lengths),
                            order=np.stack(perms),sel=np.stack(selected),**arrays)
    with (OUT/"background.npy").open("xb") as f:
        np.save(f,total/8)
    with (OUT/"owners.npy").open("xb") as f:
        np.save(f,np.array(owners,"i4"))
    meta = dict(script=sha(__file__),teacher=sha("m7src/teacher.py"),helper=sha("m24/dict_worker.py"),
                source=sha("m24/u33.json"),training=sha("m24/role_inputs.py"),rev=REV,
                data=sha(OUT/"carrier_inputs.npz"),raw=sha(OUT/"background.npy"),owners=sha(OUT/"owners.npy"),
                seed=SEED,n=n,m=m,collisions=collisions,passes=PASSES,size=SIZE)
    with (OUT/"carrier_job.json").open("x") as f:
        json.dump(meta,f,indent=2)
    print("done",m,n,collisions,time.monotonic()-start,flush=True)


def worker():
    smoke()
    job = json.loads(Path("carrier_job.json").read_text())
    if (job["script"]!=sha(__file__) or job["helper"]!=sha("dict_worker.py")
        or job["teacher"]!=sha("m7src/teacher.py") or job["data"]!=sha("carrier_inputs.npz")
        or os.getloadavg()[0]>26):
        raise ValueError("job")
    with np.load("carrier_inputs.npz") as f:
        lengths,orders,selections = f["lengths"],f["order"],f["sel"]
        def seq(a,b):
            x,p = f[a],f[b]
            if p[0]!=0 or p[-1]!=len(x) or np.diff(p).min()<1 or x.min()<0 or x.max()>=30522:
                raise ValueError("range")
            return [x[i:j].tolist() for i,j in zip(p,p[1:])]
        pre,post,words = seq("pre","pre_ptr"),seq("post","post_ptr"),seq("ids","ptr")
    n,m = job["n"],job["m"]
    if (len(words)!=n or len(pre)!=m or len(post)!=m or lengths.shape!=(PASSES,n)
        or not np.isfinite(lengths).all() or lengths.min()<=0):
        raise ValueError("input")
    encode,t,torch = teacher()
    if t.TEACHER_REV!=job["rev"] or t.DEVICE!="mps" or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    start = time.monotonic()
    rec = dict(job=sha("carrier_job.json"),torch=torch.__version__,prefix=t.QUERY_PREFIX,shards=[])
    root = Path("carrier_cache")
    root.mkdir(exist_ok=True)
    def guard(phase,k):
        mem = torch.mps.driver_allocated_memory()
        elapsed,load = time.monotonic()-start,os.getloadavg()[0]
        print(phase,k,elapsed,mem,load,flush=True)
        if mem>40*2**30 or load>26 or elapsed>3300:
            raise RuntimeError("resources")
    rng = np.random.default_rng(SEED)
    total = np.zeros((2,n,1024),"f")
    for j in range(PASSES):
        order,sel = draw(n,m,rng)
        np.testing.assert_array_equal(order,orders[j])
        np.testing.assert_array_equal(sel,selections[j])
        rows = [pre[c]+words[k]+post[c] for c,k in zip(np.repeat(sel,SIZE),order,strict=True)]
        if j==0:
            small = encode(rows[:32])
            guard("smoke",32)
            large = encode(rows[:512])
            guard("smoke",512)
            rec["agreement"] = float((small*large[:32]).sum(1).min())
            if rec["agreement"]<.999:
                raise ValueError("smoke")
        p = root/f"group{j}.npy"
        stamp = p.with_suffix(".json")
        if not stamp.exists():
            y = np.empty((n,1024),"f")
            for k in range(0,n,32768):
                y[k:k+32768] = encode(rows[k:k+32768])
                guard("queries",j*n+min(n,k+32768))
            with p.open("xb") as f:
                np.save(f,y)
            stamp.write_text(json.dumps([rec["job"],sha(p)]))
        if json.loads(stamp.read_text())!=[rec["job"],sha(p)]:
            raise ValueError("checkpoint")
        rec["shards"].append(sha(p))
        y = np.load(p)
        np.testing.assert_allclose(np.linalg.norm(y,axis=1),1.,atol=1.e-5)
        y *= lengths[j,:,None]
        add(total[j//8],order,y)
        guard("pass",j+1)
    with open("carrier_out.npy","xb") as f:
        np.save(f,total/8)
    rec.update(out=sha("carrier_out.npy"),seconds=time.monotonic()-start)
    with open("carrier_receipt.json","x") as f:
        json.dump(rec,f,indent=2)
    print(rec["out"],flush=True)


if __name__=="__main__":
    {"prepare":prepare,"worker":worker,"check":smoke}[sys.argv[1]]()
