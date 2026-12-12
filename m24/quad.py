"""U43. Independent four-word offline probes from the U42 vocabulary."""
import os
from pathlib import Path
import sys
import time
import numpy as np
from public_words import N,M,OUT as TABLE,STELLA,PROMPT,read,sha,save
from wide import groups,add,checksum,check
from dict_worker import teacher

OUT = TABLE.parent/"quad"
SEEDS = (20261219,20261220)
REPS = 32


def scripts(root):
    return {str(p):sha(root/p) for p in map(Path,("wide.py","dict_worker.py","quad.py","public_words.py"))}


def versions():
    return {k:sha("m7src/"+k+".py") for k in ("teacher","_paths","encoders")}


def bundles(n):
    for h,seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        for j in range(REPS):
            a,order,sizes = groups(n,rng)
            yield h,j,a,order,sizes


def prepare():
    from public_words import inventory
    from public_encoder import weights
    check()
    idx,_,ptr,ids = inventory()
    m = read(TABLE/"table.json")
    if (m["table"]!=sha(TABLE/"plain.safetensors") or m["input"]!=read(TABLE/"input.json")
        or m["script"]!=sha("m24/public_table.py")):
        raise ValueError("U42")
    OUT.mkdir(exist_ok=False)
    t = time.monotonic()
    old = idx[idx<N]
    ids = np.r_[old,ids].astype("i4")
    ptr = np.r_[np.arange(len(old)),len(old)+ptr].astype("i4")
    n = len(idx)
    if n%4 or n!=len(old)+M or len(ptr)!=n+1 or ptr[-1]!=len(ids):
        raise ValueError("shape")
    w = weights(TABLE/"plain.safetensors")
    bias = w[101]+w[102]
    w = w[idx]
    lengths = []
    order_hash = []
    raw = []
    r = np.empty((n//4,1024),"f")
    for h,j,a,order,sizes in bundles(n):
        if j==0:
            total = np.zeros_like(w)
        for i in range(0,len(r),4096):
            r[i:i+4096] = w[a[i:i+4096]].sum(1)+bias
        lengths.append(np.linalg.norm(r,axis=1))
        order_hash.append(checksum(order))
        add(total,r,order,sizes)
        if j in (0,1) or j%8==7:
            print("prepared",h,j+1,time.monotonic()-t,flush=True)
        if j==REPS-1:
            path = OUT/f"raw{h}.npy"
            total /= REPS
            with path.open("xb") as f:
                np.save(f,total)
            raw.append(sha(path))
        if time.monotonic()-t>720:
            raise ValueError("budget")
    p = OUT/"quad_inputs.npz"
    with p.open("xb") as f:
        np.savez_compressed(f,idx=idx,ids=ids,ptr=ptr,lengths=np.stack(lengths))
    save(OUT/"quad_job.json",dict(n=n,seeds=SEEDS,reps=REPS,orders=order_hash,raw=raw,data=sha(p),
          scripts=scripts(Path("m24")),teacher=versions(),table=sha(TABLE/"table.json"),
          encoder=sha("m24/public_encoder.py"),numpy=np.__version__))


def checkpoint(root,k,job,fn):
    p = root/f"quad{k}.npy"
    stamp = p.with_suffix(".json")
    if not stamp.exists():
        with p.open("xb") as f:
            np.save(f,fn())
        save(stamp,[job,sha(p)])
    digest = sha(p)
    if read(stamp)!=[job,digest]:
        raise ValueError("checkpoint")
    return np.load(p),digest


def smoke():
    import tempfile
    check()
    with tempfile.TemporaryDirectory() as base:
        x = np.eye(8)
        a,d = checkpoint(Path(base),0,"test",lambda:x)
        b,e = checkpoint(Path(base),0,"test",lambda:1/0)
        if d!=e or not np.array_equal(a,b) or not np.array_equal(a,x):
            raise ValueError("resume")


def worker():
    smoke()
    job = sha("quad_job.json")
    m = read(Path("quad_job.json"))
    if (m["data"]!=sha("quad_inputs.npz") or m["scripts"]!=scripts(Path("."))
        or m["teacher"]!=versions() or tuple(m["seeds"])!=SEEDS or m["reps"]!=REPS
        or os.getloadavg()[0]>26):
        raise ValueError("job")
    with np.load("quad_inputs.npz") as f:
        ptr,ids,lengths = f["ptr"],f["ids"],f["lengths"]
    n = m["n"]
    if (len(ptr)!=n+1 or ptr[0]!=0 or ptr[-1]!=len(ids) or np.diff(ptr).min()<1 or ids.min()<999
        or ids.max()>=N or n%4 or lengths.shape!=(2*REPS,n//4) or not (lengths>0).all()):
        raise ValueError("shape")
    words = [ids[a:b].tolist() for a,b in zip(ptr,ptr[1:])]
    encode,t,torch = teacher()
    if (t.TEACHER_REV!=STELLA or t.DEVICE!="mps" or t.SPEC.pooling!="mean" or t.QUERY_PREFIX!=PROMPT):
        raise ValueError("teacher")
    root = Path("quad_cache")
    root.mkdir(exist_ok=True)
    rec = dict(job=job,torch=torch.__version__,prefix=PROMPT,rev=STELLA,numpy=np.__version__,shards=[],out=[])
    start = time.monotonic()
    def guard(tag,n):
        mem,load = torch.mps.driver_allocated_memory(),os.getloadavg()[0]
        dt = time.monotonic()-start
        print(tag,n,dt,mem,load,flush=True)
        if mem>40*2**30 or dt>5100 or load>26:
            raise ValueError("budget")
    for k,(h,j,a,order,sizes) in enumerate(bundles(n)):
        if checksum(order)!=m["orders"][k]:
            raise ValueError("permutation")
        if j==0:
            total = np.zeros((n,1024),"f")
        seq = [[u for i in row for u in words[i]] for row in a]
        if k==0:
            x = encode(seq[:32])
            guard("smoke",32)
            y = encode(seq[:512])
            guard("smoke",512)
            rec["agreement"] = float((x*y[:32]).sum(1).min())
            if rec["agreement"]<.999:
                raise ValueError("smoke")
        v,d = checkpoint(root,k,job,lambda:encode(seq))
        rec["shards"].append(d)
        if k==0:
            rec["full"] = float((v[:512]*y).sum(1).min())
            if rec["full"]<.999:
                raise ValueError("full batch")
        add(total,v*lengths[k,:,None],order,sizes)
        guard("pass",k+1)
        if j==REPS-1:
            total /= REPS
            path = Path(f"quad_out{h}.npy")
            if path.exists():
                np.testing.assert_array_equal(total,np.load(path))
            else:
                with path.open("xb") as f:
                    np.save(f,total)
            rec["out"].append(sha(path))
    rec["seconds"] = time.monotonic()-start
    save(Path("quad_receipt.json"),rec)
    print(rec["out"],flush=True)


if __name__=="__main__":
    {"prepare":prepare,"worker":worker,"check":smoke}[sys.argv[1]]()
