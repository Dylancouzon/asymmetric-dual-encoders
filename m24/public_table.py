"""U42. Train the initial table and split-word correction, with no prior experiments."""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
from safetensors.numpy import load_file,save_file
from scipy.sparse import csr_matrix,hstack,diags
from public_words import BASE,OUT,M,N,STELLA,PROMPT,read,save,sha,inventory,tokenizer

REG = 4.


def design(ptr,ids,n):
    size = np.diff(ptr)
    x = csr_matrix((np.ones(len(ids),"f"),ids.copy(),ptr.copy()),shape=(len(size),n))
    x.sum_duplicates()
    count = x.copy()
    np.sqrt(count.data,out=count.data)
    x.data /= np.repeat(size,np.diff(x.indptr))
    s = np.arange(len(size))
    r = np.concatenate((s,s))
    k = np.concatenate((ids[ptr[:-1]],ids[ptr[1:]-1]))
    v = np.repeat(np.array([.5,-.5],"f"),len(s))
    edge = csr_matrix((v,(r,k)),shape=x.shape)
    return count,hstack((x,edge),format="csr")


def solve(x,y):
    b = x.T@y
    g = (x.T@x).tocsr()
    g.setdiag(g.diagonal()+REG)
    g.sort_indices()
    scale = 1/np.sqrt(g.diagonal())
    s = diags(scale)
    a = (s@g@s).tocsr()
    a.sort_indices()
    mag = float(np.linalg.norm(b))
    residual = scale[:,None]*b
    p = residual.copy()
    z = np.zeros_like(p)
    power = np.vdot(p,p)
    steps = []
    start = time.monotonic()
    for j in range(64):
        v = a@p
        alpha = power/np.vdot(v,p)
        z += alpha*p
        residual -= alpha*v
        err = float(np.linalg.norm(residual/scale[:,None])/mag)
        steps.append(err)
        if j in (0,1) or (j+1)%8==0:
            print("iteration",j+1,err,time.monotonic()-start,flush=True)
        if err<5.e-5:
            break
        norm = np.vdot(residual,residual)
        p *= norm/power
        p += residual
        power = norm
    beta = z*scale[:,None]
    actual = float(np.linalg.norm(g@beta-b)/mag)
    if not actual<1.e-4:
        raise ValueError(("residual",actual))
    return beta,dict(steps=steps,error=actual)


def test():
    rng = np.random.default_rng(20261218)
    n = 24
    rows = [rng.integers(0,n,size=k) for k in range(2,9) for _ in range(20)]
    ptr = np.cumsum([0]+list(map(len,rows)),dtype="i4")
    ids = np.concatenate(rows).astype("i4")
    s,x = design(ptr,ids,n)
    raw = np.array([np.bincount(row,minlength=n) for row in rows])
    true = np.hstack([raw/raw.sum(1,keepdims=True),np.stack([.5*(np.eye(n)[r[0]]-np.eye(n)[r[-1]]) for r in rows])])
    np.testing.assert_allclose(x.toarray(),true,atol=1.e-7)
    np.testing.assert_allclose(s.toarray(),np.sqrt(raw),atol=1.e-7)
    y = rng.normal(size=(len(rows),48)).astype("f")
    beta,info = solve(x,y)
    ref = np.linalg.solve(true.T@true+REG*np.eye(2*n),true.T@y)
    np.testing.assert_allclose(beta,ref,atol=1.e-4)
    print("dense fit checked",info["error"],flush=True)


def quant(x):
    step = np.maximum(np.max(np.abs(x),axis=1),1.e-9)/127
    q = np.rint(x/step[:,None]).clip(-127,127).astype("i1")
    if not np.isfinite(step).all() or not (step>0).all():
        raise ValueError("quantization")
    return q,step


def train():
    test()
    start = time.monotonic()
    tokenizer()
    _,_,ptr,ids = inventory()
    inp = read(OUT/"input.json")
    probe = read(OUT/"probe.json")
    job = probe["job"]
    if (job["revision"]!=STELLA or job["prefix"]!=PROMPT or job["input"]!=sha(OUT/"input.json")
        or job["script"]!=inp["script"] or probe["out"]!=sha(OUT/"isolated.npy")
        or job["helper"]!=sha("m24/dict_worker.py")
        or any(sha("m7src/"+k+".py")!=v for k,v in job["teacher"].items())
        or min(probe["agreement"],probe["aligned"])<.999):
        raise ValueError("isolated probes")
    t = np.load(OUT/"isolated.npy",mmap_mode="r")
    original = load_file(BASE/"model.safetensors")
    w = original["embeddings"]*original["weights"][:,None]
    count,x = design(ptr,ids,N)
    q = np.empty((N+M,1024),"i1")
    steps = np.empty(N+M,"f")
    q[:N],steps[:N] = original["embeddings"],original["weights"]
    y = np.empty((M,1024),"f")
    for i in range(0,M,4096):
        j = min(M,i+4096)
        a = count[i:j]@w
        v = x[i:j,:N]@t[:N]
        mag = np.linalg.norm(a+w[101]+w[102],axis=1,keepdims=True)
        rows = a+.5*mag*(t[N+i:N+j]-v)
        codes,scale = quant(rows)
        q[N+i:N+j],steps[N+i:N+j] = codes,scale
        y[i:j] = (codes*scale[:,None]-a)/mag
        for r in (i,j-1):
            word = ids[ptr[r]:ptr[r+1]]
            direct = sum(np.sqrt(n)*w[k] for k,n in Counter(word).items())
            check = direct+.5*np.linalg.norm(direct+w[101]+w[102])*(t[N+r]-t[word].mean(0))
            np.testing.assert_allclose(rows[r-i],check,atol=4.e-6)
        if i%65536==0:
            print("compiled",j,time.monotonic()-start,flush=True)
    used = np.unique(x.indices)
    print("supported",len(used),flush=True)
    beta,info = solve(x[:,used],y)
    del y
    b = np.zeros((2*N,1024),"f")
    b[used] = beta
    codes,scale = quant(b)
    p = OUT/"plain.safetensors"
    r = OUT/"fallback.npz"
    if p.exists() or r.exists():
        raise FileExistsError("table")
    save_file(dict(embeddings=q,weights=steps),str(p))
    with r.open("xb") as f:
        np.savez(f,q=codes,s=scale)
    rec = dict(script=sha(__file__),input=inp,probe=probe,numpy=np.__version__,penalty=REG,support=len(used),
               solver=info,table=sha(p),fallback=sha(r),seconds=time.monotonic()-start)
    save(OUT/"table.json",rec)
    print("done",info["error"],rec["seconds"],flush=True)


if __name__=="__main__":
    {"check":test,"train":train}[sys.argv[1]]()
