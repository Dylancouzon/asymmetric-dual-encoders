"""U45. Compress each conditional deviation into five coefficients using shared vectors."""
import sys
import time
import numpy as np
from anchor_pairs import OUT,TABLE,K,STELLA,PROMPT,sha,save,read,inputs

RIDGE = 1.e-4


def coefficients(x,y):
    # Each batch of rows has its own five-vector dictionary.
    gram = np.einsum("nkd,njd->nkj",x,x,dtype="d")
    rhs = np.einsum("nkd,nd->nk",x,y,dtype="d")
    gram += RIDGE*np.eye(x.shape[1])
    return np.linalg.solve(gram,rhs[...,None])[...,0]


def reference(x,y):
    return np.linalg.lstsq(np.vstack((x.T,np.sqrt(RIDGE)*np.eye(len(x)))),
                           np.r_[y,np.zeros(len(x))],rcond=None)[0]


def check():
    rng = np.random.default_rng(20261223)
    for n in (7,257):
        x = rng.normal(size=(n,5,1024)).astype("f")
        x[0,1] = x[0,0]
        y = rng.normal(size=(n,1024)).astype("f")
        z = coefficients(x,y)
        for i in [0,n-1]:
            np.testing.assert_allclose(z[i],reference(x[i],y[i]),atol=2.e-7)
        print("least squares verified",n,flush=True)


def basis(single,means,center,r,k,i):
    shape = single[i].shape
    return np.stack([single[i],np.broadcast_to(single[k],shape),means[r,i],
                     np.broadcast_to(means[1-r,k],shape),np.broadcast_to(center,shape)],axis=1).astype("f")


def train():
    check()
    start = time.monotonic()
    job,ids,reps,nearest = inputs()
    pos = np.searchsorted(ids,reps)
    meta = read(OUT/"probe.json")
    if (meta["job"]!=sha(OUT/"job.json") or meta["teacher"]!=STELLA or meta["prompt"]!=PROMPT
        or meta["agreement"]<.999 or len(meta["parts"])!=2*K):
        raise ValueError("worker")
    n = len(ids)
    def shard(i):
        p = OUT/f"effect{i}.npy"
        if sha(p)!=meta["parts"][i]:
            raise ValueError("shard")
        x = np.load(p,mmap_mode="r")
        if x.dtype!=np.float16 or x.shape!=(n,1024) or not np.isfinite(x).all():
            raise ValueError("data")
        return x
    means = np.zeros((2,n,1024),"f")
    grid = np.empty((K,K,1024),"f2")
    for i in range(2*K):
        x = shard(i)
        means[i//K] += x
        if i<K:
            grid[:,i] = x[pos]
        else:
            # Same probe, with independent padding/grouping in the opposite orientation.
            np.testing.assert_allclose(grid[i-K],x[pos],atol=.002)
    means = (means/K).astype("f2")
    t = np.load(TABLE/"isolated.npy",mmap_mode="r")[ids]
    single = t.astype("f2")
    center = t.mean(0,dtype="d").astype("f2")
    del t
    codes = np.empty((2,K,n,5),"f2")
    err = energy = 0.
    for i in range(2*K):
        r,a = divmod(i,K)
        x = shard(i)
        for low in range(0,n,1024):
            part = slice(low,min(n,low+1024))
            features = basis(single,means,center,r,pos[a],part)
            y = x[part].astype("f")-means[r,part].astype("f")
            b = coefficients(features,y)
            if low==0:
                np.testing.assert_allclose(b[0],reference(features[0],y[0]),atol=1.e-6)
            codes[r,a,part] = b
            delta = np.einsum("nkd,nk->nd",features,codes[r,a,part].astype("f"))-y
            err += np.sum(delta*delta,dtype="d")
            energy += np.sum(y*y,dtype="d")
        if i<2 or i%8==7:
            print("compressed",i+1,time.monotonic()-start,float(err/energy),flush=True)
        if time.monotonic()-start>820:
            raise ValueError("budget")
    if not np.isfinite(codes).all():
        raise ValueError("fit")
    path = OUT/"factor.npz"
    with path.open("xb") as f:
        np.savez(f,ids=ids,reps=reps,nearest=nearest,means=means,grid=grid,codes=codes,single=single,center=center)
    rec = dict(job=job,probe=meta,script=sha(__file__),numpy=np.__version__,penalty=RIDGE,
               fraction_error=float(err/energy),file=sha(path),bytes=path.stat().st_size,
               uncompressed=sum((OUT/f"effect{i}.npy").stat().st_size for i in range(2*K)),
               seconds=time.monotonic()-start)
    save(OUT/"fit.json",rec)
    print("trained",rec["bytes"],rec["seconds"],flush=True)


if __name__=="__main__":
    {"train":train,"check":check}[sys.argv[1]]()
