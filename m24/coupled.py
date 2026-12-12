"""D28. Cross-fit a training-only loss diagnostic without changing model selection."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator,cg
from natural_fit import load,representations
from term_scores import Features,models,run
from term_fit import data
from term_features import sha,read,save,STEP

FILE = Path("m24/d28.json")
RAW = FILE.with_suffix(".npz")
ARMS = ("unchanged","independent","coupled")
HALVES = ("even","odd")
SOURCES = ("squad-train:","esci-us:")
RIDGE = .25
LIMIT = 96


def geometry(x,y,half,meta):
    rows,t,job = load()
    if any(job[k]!=meta["training"][k] for k in job):
        raise ValueError("training")
    if [job["job"]["counts"][k]["kept"] for k in SOURCES]!=[65536]*2 or len(rows)!=131072:
        raise ValueError("source layout")
    width = x[:,24].astype("i4")
    # U56 repeats the distinct term count on each row. Recover query boundaries.
    ptr = [0]
    while ptr[-1]<len(x):
        n = int(width[ptr[-1]])
        if n<=0:
            raise ValueError("count")
        ptr.append(ptr[-1]+n)
    ptr = np.array(ptr,dtype="i4")
    np.testing.assert_array_equal(np.repeat(np.diff(ptr),np.diff(ptr)),width)
    np.testing.assert_array_equal(np.repeat(np.arange(len(rows))%2,np.diff(ptr)),half)
    sizes = np.repeat(2*width,2)
    indptr = np.r_[0,sizes.cumsum(dtype="i4")]
    values = np.empty(indptr[-1],"d")
    cols = np.empty(len(values),"i4")
    f = Features()
    for i in range(0,len(rows),STEP):
        p,lex = representations(f.f,rows[i:i+STEP])
        for j,r in enumerate(lex):
            q = i+j
            l,h = ptr[q:q+2]
            a,b = f.source.basis(r)
            basis = np.stack((a,b),axis=1).reshape(2*(h-l),1024).astype("d")
            with np.errstate(all="ignore"):
                gram = basis@basis.T
            s = slice(indptr[2*l],indptr[2*h])
            values[s] = gram.ravel()
            cols[s].reshape(len(basis),-1)[:] = np.arange(2*l,2*h)
            if j%256==0:
                np.testing.assert_array_equal(x[l:h],f.one(r,p[j])[0])
                target = y[l:h].ravel().astype("d")
                rhs = basis@(t[q].astype("d")-p[j])
                np.testing.assert_allclose((gram+.25*np.eye(len(basis)))@target,rhs,atol=1.e-6,rtol=0)
                z = np.linspace(-1.,1.,len(basis))
                np.testing.assert_allclose(z@gram@z,np.linalg.norm(z@basis)**2,atol=1.e-9,rtol=0)
        if i<2*STEP or (i+STEP)%32768==0:
            print("geometry",i+STEP,time.monotonic()-start,flush=True)
    g = csr_matrix((values,cols,indptr),shape=(len(sizes),len(sizes)))
    np.testing.assert_allclose(g.diagonal(),1.,atol=1.e-6,rtol=0)
    return ptr,g


def leaves(x,trees):
    out = np.empty((2*len(x),64),"i4")
    pred = np.empty((len(x),2),"d")
    row = np.arange(len(x))
    for h,(nodes,bias) in enumerate(trees):
        pred[:,h] = bias
        for i,tree in enumerate(nodes):
            k = np.zeros(len(x),"i4")
            for _ in range(6):
                key = tree["key"][k]
                mask = x[row,key]<=tree["value"][k]
                k = np.where(key<0,k,np.where(mask,tree["left"][k],tree["right"][k]))
            if np.any(tree["key"][k]>=0):
                raise ValueError("depth")
            out[h::2,i] = (h*64+i)*61+k
            pred[:,h]+=tree["value"][k]
        np.testing.assert_array_equal(pred[:,h],run(x,nodes,bias))
    return out,pred.ravel()


def design(ids,scale):
    return csr_matrix((scale[ids].ravel(),ids.ravel(),np.arange(len(ids)+1,dtype="i4")*ids.shape[1]),
                      shape=(len(ids),len(scale)))


def solve(a,g,e,coupled):
    it = 0
    def step(_):
        nonlocal it
        it+=1
        if time.monotonic()-start>900:
            raise TimeoutError()
    def metric(v):
        return (g@v+.25*v)/1.25 if coupled else v
    def op(z):
        return a.T@metric(a@z)+RIDGE*z
    rhs = -(a.T@metric(e))
    b,flag = cg(LinearOperator((a.shape[1],)*2,matvec=op,dtype="d"),rhs,rtol=1.e-6,atol=0,
                maxiter=LIMIT,callback=step)
    rel = float(np.linalg.norm(op(b)-rhs)/np.linalg.norm(rhs))
    if flag<0 or not np.isfinite(rel):
        raise ValueError("solver")
    return b,dict(steps=it,relative=rel,flag=int(flag),digest=hashlib.sha256(b).hexdigest())


def fixture():
    rng = np.random.default_rng(20261215)
    for n in (32,512):
        ids = rng.integers(0,8,(n,4))+8*np.arange(4)
        a = design(ids,1/np.sqrt(np.maximum(1,np.bincount(ids.ravel(),minlength=32))))
        v = rng.normal(size=(n,12))
        v /= np.linalg.norm(v,axis=1,keepdims=True)
        g = v@v.T
        e = rng.normal(size=n)
        for coupled in (False,True):
            b,_ = solve(a,csr_matrix(g),e,coupled)
            m = (g+.25*np.eye(n))/1.25 if coupled else np.eye(n)
            w = a.toarray()
            z = np.linalg.solve(w.T@m@w+RIDGE*np.eye(32),-w.T@m@e)
            np.testing.assert_allclose(w@b,w@z,rtol=0,atol=2.e-5)
        print("toy",n,flush=True)


def scores(err,g,ptr):
    q = np.add.reduceat(err*(g@err),ptr[:-1])
    y = np.add.reduceat(err**2,ptr[:-1])
    if not np.isfinite(q+y).all() or np.min(q)<-1.e-12:
        raise ValueError("error")
    return np.column_stack((q,y))


def summary(out):
    report = {}
    for arm in HALVES:
        a = out[arm]
        count = out[arm+"_size"]
        if a.shape!=(65536,3,2) or count.shape!=(65536,) or (count<=0).any():
            raise ValueError("layout")
        for k,src in enumerate(SOURCES):
            sl = slice(32768*k,32768*(k+1))
            v = a[sl,:,0].mean(0)
            s = a[sl,:,1].sum(0)/count[sl].sum()
            report[arm+"_"+src[:-1]] = dict(vector=v.tolist(),coefficient=s.tolist(),
                reduction=float(1-v[2]/v[0]),passes=bool(v[2]<=.95*v[0] and v[2]<v[1]))
    return report


def experiment():
    fixture()
    original = {}
    trees = models(original)
    if any(read(Path("m24/u56.json"))[k]!=v for k,v in original.items()):
        raise ValueError("U56")
    x,y,half = data()
    ptr,g = geometry(x,y,half,original)
    out,stats = {},{}
    for h,arm in enumerate(HALVES):
        print("leaf routes",arm,time.monotonic()-start,flush=True)
        fit = half==h
        mask = np.repeat(fit,2)
        ids,pred = leaves(x[fit],trees[arm])
        freq = np.bincount(ids.ravel(),minlength=2*64*61)
        scale = 1/np.sqrt(np.maximum(1,freq))
        a = design(ids,scale)
        err = pred-y[fit].ravel()
        train = g[mask][:,mask]
        offsets = [np.zeros(len(scale))]
        stats[arm] = {}
        for key in ARMS[1:]:
            b,info = solve(a,train,err,key=="coupled")
            offsets.append(b)
            stats[arm][key] = info
            print(arm,key,info,time.monotonic()-start,flush=True)
        del train,a,ids
        ids,pred = leaves(x[~fit],trees[arm])
        if freq[ids].min()<1:
            raise ValueError("absent leaf")
        a = design(ids,scale)
        val = g[~mask][:,~mask]
        sizes = 2*np.diff(ptr)[1-h::2]
        ptr2 = np.r_[0,sizes.cumsum()]
        err = pred-y[~fit].ravel()
        if ptr2[-1]!=len(err):
            raise ValueError("held-out rows")
        out[arm] = np.stack([scores(err+a@b,val,ptr2) for b in offsets],axis=1)
        out[arm+"_size"] = sizes
        del val,a,ids
    rep = summary(out)
    with RAW.open("xb") as f:
        np.savez_compressed(f,**out)
    save(FILE,dict(script=sha(__file__),u56=sha("m24/u56.json"),raw=sha(RAW),numpy=np.__version__,
                   scipy=scipy.__version__,order=ARMS,fit_half=HALVES,solves=stats,results=rep,
                   label="Training correction error on the opposite half only. No relevance results."))
    verify()


def verify():
    rec = read(FILE)
    if rec["script"]!=sha(__file__) or rec["u56"]!=sha("m24/u56.json") or rec["raw"]!=sha(RAW):
        raise ValueError("hash")
    with np.load(RAW) as f:
        if rec["results"]!=summary(f):
            raise ValueError("replay")
    print(json.dumps(rec["results"],indent=2))


if __name__=="__main__":
    start = time.monotonic()
    if sys.argv[1:]==["verify"]:
        verify()
    elif sys.argv[1:]==["check"]:
        fixture()
    elif len(sys.argv)==1 and not FILE.exists() and not RAW.exists():
        experiment()
    else:
        raise ValueError("use verify with existing results")
