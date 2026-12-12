"""G15. Reduced-rank regression from packed U57 to the screened teacher."""
import ctypes as ct
import hashlib
from pathlib import Path
import time
import sys
import numpy as np
from scipy.linalg import solve_triangular
import generalize as g
from natural_fit import load as training
from public_encoder import normalized
from public_words import read,sha
import public_eval as ev

ROOT = Path("m24")
TAG = "query_geometry"


def fit(x,y):
    mu = x.mean(axis=0,dtype="d")
    bias = y.mean(axis=0,dtype="d")-mu
    a = x.T@x-len(x)*np.outer(mu,mu)
    b = x.T@y-len(x)*np.outer(mu,mu+bias)-a
    ridge = .1*np.trace(a)/len(a)
    a.flat[::len(a)+1] += ridge
    l = np.linalg.cholesky(a)
    cross = solve_triangular(l,b,lower=True)
    u,s,v = np.linalg.svd(cross,full_matrices=False)
    left = solve_triangular(l.T,u[:,:32]*s[:32],lower=False)
    right = v[:32]
    np.testing.assert_allclose(left.T@a@left,np.diag(s[:32]**2),atol=1e-7)
    np.testing.assert_allclose(left.T@b,(s[:32]**2)[:,None]*right,atol=1e-7)
    intercept = bias-mu@left@right
    parts = tuple(z.astype("f") for z in (bias,intercept,left,right))
    return parts,dict(n=len(x),ridge=ridge,bytes=sum(z.nbytes for z in parts[1:]),
                      digest=hashlib.sha256(b"".join(z.tobytes() for z in parts)).hexdigest())


def transform(x,parts):
    _,intercept,left,right = parts
    return normalized(x+intercept+(x@left)@right)


def load(rec):
    start = time.monotonic()
    model = g.frozen()
    shared = g.variant(model,True)
    rows,y,meta = training()
    if meta["job"]["data"]!=read(ROOT/"d20.json")["questions"]:
        raise ValueError("train identity")
    rec.update(source=sha(__file__),u57=sha(ROOT/"u57.json"),training=meta,
               helper=sha(g.__file__),fits={})
    x = np.empty_like(y)
    for i,v in enumerate(rows):
        ids = np.array(v,"i4")
        if ids.min()<0 or ids.max()>=30522 or not 2<=len(ids)<=512:
            raise ValueError("token bounds")
        n = model.run(ct.byref(model.assets),ids.ctypes.data,len(ids),x[i].ctypes.data,None,None,None,None)
        if n<=0:
            raise ValueError("teacher text")
        if i in (31,511) or (i+1)%32768==0:
            print(i+1,time.monotonic()-start,flush=True)
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=1e-5)
    models = {}
    for key,sl in (("even",slice(0,None,2)),("odd",slice(1,None,2)),("joint",slice(None))):
        models[key],rec["fits"][key] = fit(x[sl],y[sl])
        print(key,rec["fits"][key],time.monotonic()-start,flush=True)
    def encode(task,texts,_):
        if time.monotonic()-start>240:
            raise TimeoutError("G15")
        z = np.stack([model.encode(t) for t in texts])
        base = np.stack([shared.encode(t) for t in texts])
        out = dict(full=z,shared=base,constant=normalized(z+models["joint"][0]),
                   transferred=transform(base,models["joint"]))
        out.update({k:transform(z,p) for k,p in models.items()})
        return out
    return encode


def verify():
    ev.verify(TAG)
    groups = read(ROOT/"generalize.json")["partitions"]
    results = []
    with np.load(ROOT/(TAG+".npz")) as cur,np.load(ROOT/"generalize.npz") as orig:
        for t in ev.TASKS:
            for k in ("full","shared"):
                np.testing.assert_array_equal(cur[t+"_"+k],orig[t+"_"+k])
            ideal = ev.receipt(t)[2]["ideal_count"].astype(int)
            mask = np.unpackbits(np.frombuffer(bytes.fromhex(groups[t]["bits"]),"u1"))[:len(ideal)]==0
            w = 1/np.log2(np.arange(2,12))
            def scores(k):
                return (np.unpackbits(cur[t+"_"+k],axis=1)[:,:10]@w)/w.cumsum()[ideal-1]
            d = scores("joint")-scores("full")
            results.append(d[mask].mean())
    print("natural misses",results,np.mean(results))


if __name__=="__main__":
    if len(sys.argv)==1:
        ev.evaluate(TAG,load,[(k,"full") for k in ("constant","even","odd","joint")]+
                    [("joint","constant"),("joint","v1"),("transferred","shared"),("transferred","v1")])
    verify()
