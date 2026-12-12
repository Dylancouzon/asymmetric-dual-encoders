"""U46. Marginal effects in coherent artificial triples, on fixed public input words."""
import os
from pathlib import Path
import sys
import time
import numpy as np
from public_words import OUT as TABLE,N,STELLA,PROMPT,inventory,read,save,sha
from quad import OUT as PARENT,versions,checkpoint
from dict_worker import teacher

OUT = TABLE.parent/"deletion"
SEEDS = (20261224,20261225)
REPS = 4
BATCH = 16384


def scripts(root):
    return {k:sha(root/(k+".py")) for k in ("deletion","public_words","wide","quad","dict_worker")}


def triples(x,r):
    n = len(x)
    rows = np.empty((n,3),"i4")
    for start in range(0,n,4096):
        part = slice(start,start+4096)
        subset = r.choice(n,2048,replace=False)
        q = x[part]
        with np.errstate(all="ignore"):
            scores = q@x[subset].T
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite")
        if start==0:
            np.testing.assert_allclose(scores[:8,:32],q[:8].astype("d")@x[subset[:32]].astype("d").T,atol=1.e-6)
        ii = np.flatnonzero((subset>=start)&(subset<start+len(q)))
        scores[subset[ii]-start,ii] = -np.inf
        # Sort the top 16 before drawing. Check all membership ties at the boundary.
        pick = np.argpartition(-scores,16,axis=1)[:,:17]
        values = np.take_along_axis(scores,pick,axis=1)
        p = np.arange(len(q))[:,None]
        order = np.argsort(-values,axis=1)
        best = pick[p,order[:,:16]]
        ties = np.flatnonzero(values[p[:,0],order[:,15]]==values[p[:,0],order[:,16]])
        if len(ties):
            best[ties] = np.argsort(-scores[ties],axis=1,kind="stable")[:,:16]
        best.sort(axis=1)
        chosen = np.argsort(r.random(best.shape),axis=1)[:,:3]
        rows[part] = subset[best[p,chosen]]
        if start==0:
            for j in range(8):
                full = np.argsort(-scores[j],kind="stable")[:16]
                np.testing.assert_array_equal(np.sort(full),best[j])
    return rows,r.integers(0,4,n,dtype="i4")


def lengths(w,bias,context):
    n = len(context)
    out = np.empty((n,2),"f")
    for i in range(0,n,2048):
        part = slice(i,i+2048)
        short = w[context[part]].sum(1)+bias
        out[part,0] = np.linalg.norm(short,axis=1)
        out[part,1] = np.linalg.norm(short+w[part],axis=1)
    return out


def combine(v,l):
    short,long = v
    return long*l[:,1,None]-short*l[:,0,None]


def check():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        x,h = checkpoint(Path(tmp),0,"test",lambda:np.eye(10))
        y,g = checkpoint(Path(tmp),0,"test",lambda:1/0)
        np.testing.assert_array_equal(x,y)
        assert h==g
    r = np.random.default_rng(SEEDS[0])
    for n in (32,512):
        w = r.normal(size=(n,64)).astype("f")
        bias = r.normal(size=64).astype("f")
        c = np.array([r.choice(np.delete(np.arange(n),i),3,replace=False) for i in range(n)])
        l = lengths(w,bias,c)
        a = w[c].sum(1)+bias
        v = np.stack([a,a+w])
        v /= np.linalg.norm(v,axis=2,keepdims=True)
        np.testing.assert_allclose(combine(v,l),w,atol=2.e-6)
    print("additive teacher and checkpoint verified",flush=True)


def prepare():
    from public_encoder import weights,normalized
    check()
    start = time.monotonic()
    idx,_,ptr,ids = inventory()
    p = read(PARENT/"models.json")
    parent = PARENT/"weighted.safetensors"
    if (p["files"]["weighted"]["sha"]!=sha(parent) or p["job"]["table"]!=sha(TABLE/"table.json")
        or p["job"]["data"]!=sha(PARENT/"quad_inputs.npz") or p["script"]!=sha("m24/quad_table.py")
        or read(TABLE/"table.json")["probe"]["out"]!=sha(TABLE/"isolated.npy")):
        raise ValueError("U43")
    with np.load(PARENT/"quad_inputs.npz") as f:
        np.testing.assert_array_equal(idx,f["idx"])
        ids,ptr = f["ids"],f["ptr"]
    OUT.mkdir(exist_ok=False)
    w = weights(parent)
    x = np.load(TABLE/"isolated.npy",mmap_mode="r")[idx,:128]
    x = normalized(x-x.mean(0,dtype="d").astype("f"))
    bias = w[101]+w[102]
    w = w[idx]
    context,position,mag = [],[],[]
    for seed in SEEDS:
        r = np.random.default_rng(seed)
        for _ in range(REPS):
            c,k = triples(x,r)
            if (c==np.arange(len(w))[:,None]).any() or (np.diff(np.sort(c,axis=1),axis=1)==0).any():
                raise ValueError("overlap")
            context.append(c)
            position.append(k)
            mag.append(lengths(w,bias,c))
            print("pass",len(context),time.monotonic()-start,flush=True)
            if time.monotonic()-start>720:
                raise ValueError("budget")
    path = OUT/"del_inputs.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,ids=ids,ptr=ptr,context=np.stack(context),position=np.stack(position),lengths=np.stack(mag))
    save(OUT/"del_job.json",dict(data=sha(path),scripts=scripts(Path("m24")),helper=sha("m24/public_encoder.py"),
            parent=sha(PARENT/"models.json"),teacher=versions(),n=len(idx),seeds=SEEDS,reps=REPS,
            numpy=np.__version__,seconds=time.monotonic()-start))


def worker():
    check()
    job = read(Path("del_job.json"))
    h = sha("del_job.json")
    if (job["scripts"]!=scripts(Path(".")) or job["teacher"]!=versions() or job["data"]!=sha("del_inputs.npz")
        or tuple(job["seeds"])!=SEEDS or job["reps"]!=REPS or os.getloadavg()[0]>26):
        raise ValueError("job")
    n = job["n"]
    with np.load("del_inputs.npz") as f:
        ptr,ids,c,k,l = [f[key] for key in ("ptr","ids","context","position","lengths")]
    if (ptr[0] or ptr[-1]!=len(ids) or len(ptr)!=n+1 or np.diff(ptr).min()<1 or ids.min()<999 or ids.max()>=N
        or c.shape!=(2*REPS,n,3) or k.shape!=c.shape[:2] or l.shape!=(2*REPS,n,2)
        or c.min()<0 or c.max()>=n or k.min()<0 or k.max()>=4 or not (l>0).all()
        or (c==np.arange(n)[None,:,None]).any() or (np.diff(np.sort(c,axis=2),axis=2)==0).any()):
        raise ValueError("shape")
    words = [ids[i:j].tolist() for i,j in zip(ptr,ptr[1:])]
    encode,t,torch = teacher()
    if t.DEVICE!="mps" or t.TEACHER_REV!=STELLA or t.QUERY_PREFIX!=PROMPT or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    root = Path("del_cache")
    root.mkdir(exist_ok=True)
    rec = dict(job=h,teacher=STELLA,prefix=PROMPT,torch=torch.__version__,parts=[],out=[])
    start = time.monotonic()
    def guard(tag,n):
        dt = time.monotonic()-start
        mem,load = torch.mps.driver_allocated_memory(),os.getloadavg()[0]
        print(tag,n,dt,mem,load,flush=True)
        if dt>5100 or mem>40*2**30 or load>26:
            raise ValueError("resource cap")
    for j in range(2*REPS):
        if j%REPS==0:
            total = np.zeros((n,1024),"f")
        for first in range(0,n,BATCH):
            s = slice(first,min(n,first+BATCH))
            small,big = [],[]
            for i,ctx in enumerate(c[j,s].tolist(),first):
                small.append([a for b in ctx for a in words[b]])
                ctx.insert(k[j,i],i)
                big.append([a for b in ctx for a in words[b]])
            if j==first==0:
                a = encode(big[:32])
                guard("smoke",32)
                b = encode(big[:512])
                guard("smoke",512)
                rec["agreement"] = float((a*b[:32]).sum(1).min())
                if rec["agreement"]<.999:
                    raise ValueError("smoke")
            def run():
                u = encode(small)
                v = encode(big)
                if j==first==0 and (b*v[:512]).sum(1).min()<.999:
                    raise ValueError("order")
                return combine((u,v),l[j,s])
            d,key = checkpoint(root,len(rec["parts"]),h,run)
            if d.shape!=(len(big),1024) or not np.isfinite(d).all():
                raise ValueError("delta")
            total[s] += d
            rec["parts"].append(key)
            guard("queries",2*(j*n+first+len(big)))
        if j%REPS==REPS-1:
            path = Path(f"del_out{j//REPS}.npy")
            total /= REPS
            if path.exists():
                np.testing.assert_array_equal(total,np.load(path))
            else:
                with path.open("xb") as f:
                    np.save(f,total)
            rec["out"].append(sha(path))
            print("saved",path,rec["out"][-1],flush=True)
    rec["seconds"] = time.monotonic()-start
    save(Path("del_receipt.json"),rec)


if __name__=="__main__":
    {"check":check,"prepare":prepare,"worker":worker}[sys.argv[1]]()
