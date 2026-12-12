"""G10. Exact normalized margin loss for fixed packed term directions."""
import ctypes as ct
import hashlib
from pathlib import Path
import subprocess
import tempfile
import time
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from public_words import read,save,sha,STELLA
from public_encoder import normalized
import generalize as g
import public_eval as ev
import overlap
from judgments import CACHE

ROOT = Path("m24")
TAG = "leaf_rank"
TEMP = .05


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def bank(rec):
    meta = read(CACHE/"meta.json")
    keep,info = overlap.flags("u4",overlap.index())
    orig = read(ROOT/"overlap.json")
    if (info!=orig["sets"]["u4"] or sha(overlap.__file__)!=orig["script"] or
        meta["teacher"]!=STELLA or meta["script"]!=sha(ROOT/"judgments.py") or
        any(sha(CACHE/k)!=v for k,v in [("questions.json",meta["questions"]),("pairs.npy",meta["pairs"]),
                                        ("titles.npy",meta["titles"]["sha"])])):
        raise ValueError("U4")
    docs = np.load(CACHE/"titles.npy")
    text = read(CACHE/"questions.json")
    pairs = np.load(CACHE/"pairs.npy")
    pairs = pairs[keep[pairs[:,0]]].copy()
    pairs[:,0] = np.cumsum(keep)[pairs[:,0]]-1
    q,a,b = pairs.T
    n = int(keep.sum())
    graph = csr_matrix((np.ones(len(q)*2), (np.r_[q,q],n+np.r_[a,b])),shape=(n+len(docs),)*2)
    _,group = connected_components(graph,directed=False)
    half = (group[:n]%2).astype(bool)
    if np.intersect1d(pairs[half[q],1:],pairs[~half[q],1:]).size or not .35<half.mean()<.65:
        raise ValueError("pair split")
    rec.update(bank=info,split=digest(half),pairs=len(q),sizes=[int(half.sum()),int((~half).sum())])
    return [s for s,m in zip(text,keep,strict=True) if m],q,docs[a]-docs[b],half


def trace(full,text,idx,d,rec):
    a = full.arrays
    records = [full.encode(s,True) for s in text]
    keys = [list(dict.fromkeys(r[1][1:-1])) for r in records]
    sizes = np.array(list(map(len,keys)))
    if sizes.min()<1 or sizes.max()>32:
        raise ValueError("unsupported query")
    ix = np.repeat(np.arange(len(keys)),sizes)
    flat = np.concatenate(keys).astype("i4")
    if flat.min()<0 or flat.max()>=len(a["features"]):
        raise ValueError("term bounds")
    bases = np.stack([r[-1] for r in records])
    features,weights = [np.vstack([r[j][:n] for r,n in zip(records,sizes,strict=True)]) for j in (2,3)]
    vectors = np.empty((len(flat),2,1024),"f")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp)/"dir.dylib"
        build = read(ROOT/"u57.json")["build"]
        if any(sha(ROOT/f)!=build["scripts"][f] for f in ("term_native.cpp","native_public.cpp")):
            raise ValueError("native")
        subprocess.run(build["flags"]+["m24/leaf_directions.cpp","-o",str(lib)],check=True)
        run = ct.CDLL(str(lib)).directions
        run.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
        if run(ct.byref(full.assets),flat.ctypes.data,len(flat),vectors.ctypes.data):
            raise ValueError("directions")
    pred = np.broadcast_to(a["bias"],weights.shape).copy()
    leaves = np.empty((len(flat),2,64),"i4")
    row = np.arange(len(flat))
    for side,j in np.ndindex(2,64):
        nodes = a["tree"][side,j]
        val = a["threshold"][side,j]
        pos = np.zeros(len(flat),"i4")
        for _ in range(6):
            k,l,r = nodes[pos].T
            pos = np.where(k<0,pos,np.where(features[row,k]<=val[pos],l,r))
        if (nodes[pos,0]>=0).any():
            raise ValueError("leaf")
        leaves[:,side,j] = (side*64+j)*61+pos
        pred[:,side]+=val[pos]
    np.testing.assert_array_equal(pred.astype("f"),weights)
    size = 2*sizes.max()+1
    j = 1+2*(np.arange(len(flat))-np.repeat(np.cumsum(sizes)-sizes,sizes))
    gram = np.zeros((len(text),size,size))
    proj = np.zeros((len(idx),size))
    # Chunk the term directions by question to bound working memory.
    for lo in range(0,len(text),128):
        hi = min(lo+128,len(text))
        sl = slice(*np.searchsorted(ix,[lo,hi]))
        x = np.zeros((hi-lo,size,1024),"f")
        x[:,0] = bases[lo:hi]
        for h in (0,1):
            x[ix[sl]-lo,j[sl]+h] = vectors[sl,h]
        gram[lo:hi] = x@x.transpose(0,2,1)
        mask = (idx>=lo)&(idx<hi)
        proj[mask] = np.einsum("ijd,id->ij",x[idx[mask]-lo],d[mask])
    ptr = np.arange(0,leaves.size+1,64)
    design = csr_matrix((np.ones(leaves.size),leaves.ravel(),ptr),shape=(2*len(ix),a["threshold"].size))
    actual = np.stack([r[0] for r in records])
    rec["vectors"] = digest(actual)
    return ix,j,gram,proj,design,weights.astype("d"),np.einsum("ij,ij->i",actual[idx],d)


def train(data,idx,mask):
    ix,j,gram,proj,design,w,reference = data
    scale = 1/np.sqrt(np.maximum(1,design.T@np.repeat(mask[ix].astype("d"),2)))
    n = len(mask)
    base = np.zeros(gram.shape[:2])
    base[:,0] = 1.
    ri = np.repeat(ix,2)
    ci = np.column_stack([j,j+1]).ravel()
    weight = 1/np.bincount(idx)[idx]
    def score(beta):
        z = base.copy()
        z[ri,ci] = w.ravel()+design@(beta*scale)
        gz = np.einsum("ijk,ik->ij",gram,z)
        norm = np.sqrt(np.einsum("ij,ij->i",gz,z))
        margin = np.einsum("ij,ij->i",proj,z[idx])/norm[idx]
        return gz,norm,margin
    def fun(beta):
        gz,norm,m = score(beta)
        mass = weight*mask[idx]
        loss = TEMP**2*(mass@np.logaddexp(0,-m/TEMP))+.25*(beta@beta)
        direction = -TEMP*expit(-m/TEMP)*mass
        grad = np.zeros_like(gz)
        np.add.at(grad,idx,proj*(direction/norm[idx])[:,None])
        grad -= gz*(np.bincount(idx,weights=direction*m,minlength=n)/norm**2)[:,None]
        return loss,scale*(design.T@grad[ri,ci])+.5*beta

    init = np.zeros(len(scale))
    before = score(init)[2]
    np.testing.assert_allclose(before,reference,atol=2.e-6,rtol=0)
    direction = np.random.default_rng(20261212).normal(size=len(scale))
    direction/=np.linalg.norm(direction)
    pt = direction*.1
    step = 1.e-5*direction
    finite = (fun(pt+step)[0]-fun(pt-step)[0])/2.e-5
    np.testing.assert_allclose(finite,fun(pt)[1]@direction,atol=1.e-7)
    res = minimize(fun,init,jac=True,method="L-BFGS-B",options=dict(maxiter=40))
    if not np.isfinite(res.fun) or res.fun>=fun(init)[0]:
        raise ValueError("fit")
    test = ~mask if not mask.all() else mask
    def metrics(m):
        mass = weight*test[idx]/test.sum()
        return dict(accuracy=float(mass@(m>0)),loss=float(mass@np.logaddexp(0,-m/TEMP)))
    delta = scale*res.x
    return delta,dict(steps=int(res.nit),converged=bool(res.success),before=metrics(before),
                      after=metrics(score(res.x)[2]),digest=digest(delta))


def load(rec):
    start = time.monotonic()
    parent = g.frozen()
    rec.update(script=sha(__file__),helper=sha(g.__file__),cpp=sha(ROOT/"leaf_directions.cpp"),
               overlap=sha(ROOT/"overlap.json"),u57=sha(ROOT/"u57.json"),fit={})
    texts,idx,d,half = bank(rec)
    print("split",rec["sizes"],time.monotonic()-start,flush=True)
    data = trace(parent,texts,idx,d,rec)
    for k,mask in (("a",half),("b",~half),("full",np.ones_like(half))):
        delta,rec["fit"][k] = train(data,idx,mask)
        print(k,rec["fit"][k],time.monotonic()-start,flush=True)
    a = parent.arrays
    change = delta.reshape(a["threshold"].shape)
    if np.any(change[a["tree"][...,0]>=0]):
        raise ValueError("split changed")
    tuned = g.variant(parent,threshold=a["threshold"]+change)
    bank_models = dict(full=parent,rank=tuned,shared=g.variant(parent,True),shared_rank=g.variant(tuned,True))
    def encode(task,texts,_):
        if time.monotonic()-start>300:
            raise TimeoutError("G10")
        return {k:np.stack([v.encode(s) for s in texts]) for k,v in bank_models.items()}
    return encode


if __name__=="__main__":
    if len(sys.argv)==1:
        ev.evaluate(TAG,load,[("rank","full"),("rank","v1"),("shared_rank","shared"),("shared_rank","v1")])
    ev.verify(TAG)
    with np.load(ROOT/(TAG+".npz")) as cur,np.load(ROOT/"generalize.npz") as orig:
        for k in ("full","shared"):
            for t in ev.TASKS:
                np.testing.assert_array_equal(cur[t+"_"+k],orig[t+"_"+k])
