"""U28. Orthogonal residuals from balanced unseen combinations of lexical rows."""
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from dict_worker import sha,teacher

SEED = 20261212
PASSES = 64


def grouped(n,rng):
    count = (n+3)//4
    sizes = np.full(count,4,"i4")
    sizes[-3:] = 3
    if sizes.sum()!=n:
        raise ValueError("remainder")
    order = rng.permutation(n)
    a = np.full((count,4),n,"i4")
    a[:-3] = order[:-9].reshape(-1,4)
    a[-3:,:3] = order[-9:].reshape(-1,3)
    return a,order,sizes


def errors(w,groups,teacher_vec,check=False):
    markers = w[:2].astype("d")
    out = np.empty((2,len(groups),1024),"f")
    for i in range(0,len(groups),512):
        rows = w[groups[i:i+512]+2].astype("d")
        x = np.concatenate([np.broadcast_to(markers,(len(rows),2,1024)),rows],axis=1)
        raw = x.sum(1)
        r = np.linalg.norm(raw,axis=1,keepdims=True)
        err = teacher_vec[i:i+len(x)]*r-raw
        gram = x@x.transpose(0,2,1)
        coeff = np.linalg.pinv(gram,hermitian=True,rcond=1.e-12)@(x@err[:,:,None])
        perp = err-(coeff.transpose(0,2,1)@x)[:,0,:]
        if check and (i==0 or i+len(x)==len(groups)):
            for j in (0,-1):
                u = x[j].T
                ref = err[j]-u@np.linalg.lstsq(u,err[j],rcond=1.e-6)[0]
                np.testing.assert_allclose(ref,perp[j],atol=1.e-7)
            np.testing.assert_allclose(x@perp[:,:,None],0.,atol=1.e-6)
        out[0,i:i+len(x)] = err
        out[1,i:i+len(x)] = perp
    if not np.isfinite(out).all():
        raise ValueError("projection")
    return out


def accumulate(total,delta,order,sizes):
    for k in range(2):
        y = delta[k]
        y -= (sizes.astype("d")@y/len(order)).astype("f")
        total[k,order] += np.repeat(y,sizes,axis=0)


def test():
    rng = np.random.default_rng(SEED)
    for n in (13,2053):
        groups,order,sizes = grouped(n,rng)
        np.testing.assert_array_equal(groups[groups!=n],order)
        w = rng.normal(size=(n+3,1024)).astype("f")
        w[-1] = 0
        w[1] = w[0]
        t = rng.normal(size=(len(groups),1024)).astype("f")
        t /= np.linalg.norm(t,axis=1,keepdims=True)
        delta = errors(w,groups,t,True)
        total = np.zeros((2,n,1024),"f")
        accumulate(total,delta,order,sizes)
        for i,g in enumerate(groups):
            np.testing.assert_allclose(total[:,g[0]],delta[:,i])
        np.testing.assert_allclose(total.mean(1,dtype="d"),0.,atol=1.e-6)
    print("verified SVD and group assignment",flush=True)


def run():
    test()
    source = Path("orth_source.json")
    meta = json.loads(source.read_text())
    if (meta["rows"]!=sha("orth_rows.npz") or meta["teacher"]!=sha("m7src/teacher.py")
        or meta["helper"]!=sha("dict_worker.py") or os.getloadavg()[0]>26):
        raise ValueError("input or load")
    with np.load("orth_rows.npz") as f:
        n = len(f["idx"])
        ptr,ids = f["ptr"],f["ids"]
        w = f["q"]*f["s"][:,None]
    if n!=meta["n"] or len(w)!=n+2 or ptr[-1]!=len(ids) or np.diff(ptr).min()<1:
        raise ValueError("size")
    w = np.vstack([w,np.zeros(1024,"f")])
    words = [ids[i:j].tolist() for i,j in zip(ptr,ptr[1:])]+[[]]
    encode,t,torch = teacher()
    if t.TEACHER_REV!=meta["rev"] or t.DEVICE!="mps" or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    start = time.monotonic()
    run_id = [sha(source),sha(__file__),SEED,PASSES]
    r = dict(job=run_id,torch=torch.__version__,prefix=t.QUERY_PREFIX,shards=[])
    def guard(stage,j):
        mem = torch.mps.driver_allocated_memory()
        elapsed = time.monotonic()-start
        load = os.getloadavg()[0]
        print(stage,j,elapsed,mem,load,flush=True)
        if mem>40*2**30 or load>26 or elapsed>2400:
            raise RuntimeError("resource guard")
    def checkpoint(p,build):
        stamp = p.with_suffix(".json")
        if stamp.exists():
            if json.loads(stamp.read_text())!=[run_id,sha(p)]:
                raise ValueError("resume")
        else:
            with p.open("xb") as f:
                np.save(f,build())
            stamp.write_text(json.dumps([run_id,sha(p)]))
        return np.load(p)
    root = Path("orth_cache")
    root.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    total = np.zeros((2,n,1024),"f")
    for j in range(PASSES):
        if j%32==0:
            total.fill(0)
        groups,order,sizes = grouped(n,rng)
        rows = [[i for k in g for i in words[k]] for g in groups]
        if j==0:
            smoke = encode(rows[:32])
            guard("smoke",32)
            larger = encode(rows[:512])
            guard("smoke",512)
            r["agreement"] = float((smoke*larger[:32]).sum(1).min())
            if r["agreement"]<.999:
                raise ValueError("batch")
        p = root/f"pass{j}.npy"
        y = checkpoint(p,lambda:encode(rows))
        if j==0:
            np.testing.assert_array_equal(checkpoint(p,lambda:None),y)
        r["shards"].append(sha(p))
        delta = errors(w,groups,y,True)
        accumulate(total,delta,order,sizes)
        guard("pass",j+1)
        if (j+1)%32==0:
            part = root/f"mean{j//32}.npy"
            if not part.exists():
                with part.open("xb") as f:
                    np.save(f,total/32)
            else:
                np.testing.assert_array_equal(np.load(part),total/32)
    a,b = [np.load(root/f"mean{k}.npy",mmap_mode="r") for k in range(2)]
    with open("orth_out.npz","xb") as f:
        np.savez(f,full=((a[0]+b[0])*.5).astype("f2"),early=a[1].astype("f2"),late=b[1].astype("f2"))
    r.update(output=sha("orth_out.npz"),seconds=time.monotonic()-start)
    with open("orth_receipt.json","x") as f:
        json.dump(r,f,indent=2)
    print(r["output"],flush=True)


if __name__=="__main__":
    {"test":test,"run":run}[sys.argv[1]]()
