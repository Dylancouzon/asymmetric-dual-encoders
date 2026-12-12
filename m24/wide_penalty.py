"""U33. Constrain updates to preserve screened natural query sums."""
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix,diags
from rank_loss import compact_design
from role_inputs import training,source,OUT as ROLES
from wide import OUT,sha
from word_check import Frozen


def matrix(idx):
    rows,_,info = training()
    if info!=json.loads(Path("m24/u24.json").read_text())["job"]["inputs"]:
        raise ValueError("U24")
    texts,_ = source()
    with np.load(ROLES/"bags.npz") as f:
        keep = f["keep"]
    if (len(rows)!=len(keep) or len(keep)!=307244 or np.diff(keep).min()<1
        or keep.min()<0 or keep.max()>=len(texts)):
        raise ValueError("order")
    del rows
    model = Frozen()
    t = time.monotonic()
    bags = []
    for i in range(0,len(keep),4096):
        batch = [texts[k] for k in keep[i:i+4096]]
        for e in model.tok.encode_batch_fast(batch):
            if e.ids[0]!=101 or e.ids[-1]!=102:
                raise ValueError("specials")
            bags.append(e.ids[1:-1])
        if i in (0,4096) or i%65536==0:
            print("tokenized",len(bags),time.monotonic()-t,flush=True)
    n = np.array(list(map(len,bags)),"i4")
    x = compact_design(bags,len(model.w))[:,idx]
    x.data /= np.repeat(np.sqrt(np.maximum(n,1).astype("f")),np.diff(x.indptr))
    active = np.flatnonzero(x.getnnz(axis=0))
    x = x[:,active]
    g = (x.T@x).tocsr()
    g.sort_indices()
    mean = g.diagonal().sum(dtype="d")/len(idx)
    g.data /= np.float32(mean)
    print("matrix",x.shape,x.nnz,g.nnz,mean,time.monotonic()-t,flush=True)
    return active,g,dict(u24=sha("m24/u24.json"),source=info,active=len(active),empty=int(sum(n==0)),
                         nnz=x.nnz,gram_nnz=g.nnz,mean_diag=float(mean))


def solve(g,b):
    # Conjugate gradients on the symmetric diagonally scaled system, all RHS together.
    d = 1/np.sqrt(1+g.diagonal())
    scale = diags(d)
    m = (scale@g@scale).tocsr()
    m.setdiag(m.diagonal()+d*d)
    m.sort_indices()
    den = np.linalg.norm(b)
    x = np.zeros_like(b)
    r = b*d[:,None]
    p = r.copy()
    rho = np.vdot(r,r)
    start = time.monotonic()
    for i in range(64):
        y = m@p
        step = rho/np.vdot(p,y)
        x += step*p
        r -= step*y
        test = float(np.linalg.norm(r/d[:,None])/den)
        if i in (0,1) or i%5==4:
            print("step",i+1,test,time.monotonic()-start,flush=True)
        if test<5.e-5:
            v = x*d[:,None]
            err = float(np.linalg.norm((g@v)+v-b)/den)
            if err<1.e-4:
                return v,dict(steps=i+1,relative=err)
            raise ValueError(("residual",err))
        nxt = np.vdot(r,r)
        p *= nxt/rho
        p += r
        rho = nxt
    raise ValueError("no convergence")


def check():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(64,15)).astype("f")*np.geomspace(1,30,15,dtype="f")
    g = x.T@x/64
    b = rng.normal(size=(15,30)).astype("f")
    y,_ = solve(csr_matrix(g),b)
    ref = np.linalg.solve(np.eye(15)+g,b)
    np.testing.assert_allclose(y,ref,rtol=0,atol=1.e-4)
    print("dense reference verified",flush=True)


if __name__=="__main__":
    check()
    meta = json.loads((OUT/"wide_job.json").read_text())
    if sha(OUT/"wide_inputs.npz")!=meta["data"]:
        raise ValueError("input")
    with np.load(OUT/"wide_inputs.npz") as f:
        active,g,info = matrix(f["idx"])
    path = OUT/"penalty.npz"
    with path.open("xb") as f:
        np.savez(f,active=active,data=g.data,indices=g.indices,indptr=g.indptr)
    info.update(script=sha(__file__),matrix=sha(path),input=meta["data"])
    with (OUT/"penalty.json").open("x") as f:
        json.dump(info,f,indent=2)
