"""D17. Offline directions with privileged per-query coefficients, diagnostic only."""
import hashlib
from pathlib import Path
import numpy as np

from forms import inputs,OUT as WORDS,TABLE
from natural_fit import Forms,normalized,representations
from public_words import inventory,sha,read

ARMS = ("lexical","isolated","joint","unregularized")


class Active:
    def __init__(self):
        self.f = Forms()
        idx,_,_,_ = inventory()
        _,ptr,_,cat = inputs()
        self.t = np.load(TABLE/"isolated.npy",mmap_mode="r")
        if sha(TABLE/"isolated.npy")!=read(TABLE/"table.json")["probe"]["out"]:
            raise ValueError("teacher")
        avg = np.zeros(1024,"d")
        for i in range(0,len(idx),4096):
            avg += self.t[idx[i:i+4096]].sum(0,dtype="d")
        self.center = (avg/len(idx)).astype("f")
        self.part = []
        for i,h in enumerate(self.f.fit["worker"]["parts"]):
            p = WORDS/f"quad{i}.npy"
            if sha(p)!=h:
                raise ValueError("forms")
            self.part.append(np.load(p,mmap_mode="r"))
        self.index = np.argsort(np.argsort(np.diff(ptr),kind="stable"))
        if sum(map(len,self.part))!=len(cat):
            raise ValueError("total")

    def item(self,k):
        if k<self.f.n:
            return self.f.w[k],self.t[k]
        j = k-self.f.n
        i = self.index[j]
        return self.f.extra[j],self.part[i//8192][i%8192]

    def basis(self,row):
        keys = sorted(set(row[1:-1]))
        if not keys:
            return np.empty((0,1024),"f"),np.empty((0,1024),"f")
        w,t = map(np.stack,zip(*(self.item(k) for k in keys)))
        return normalized(w),normalized(t-self.center)


def project(a,y,lam,check=False):
    if not len(a):
        return np.zeros(1024,"d")
    a = a.astype("d")
    if lam:
        with np.errstate(all="ignore"):
            q = np.linalg.solve(a@a.T+lam*np.eye(len(a)),a@y)
    else:
        q = np.linalg.lstsq(a.T,y,rcond=1.e-8)[0]
    delta = q@a
    if not np.isfinite(delta).all() or np.linalg.norm(y-delta)>np.linalg.norm(y)+1.e-7:
        raise ValueError("projection")
    if check:
        b = np.vstack([a.T,np.sqrt(lam)*np.eye(len(a))])
        target = np.r_[y,np.zeros(len(a))]
        np.testing.assert_allclose(delta,np.linalg.lstsq(b,target,rcond=1.e-8)[0]@a,atol=1.e-7)
    return delta


def load(rec):
    from prepare import get_vectors
    model = Active()
    rec.update(script=sha(__file__),parent=sha("m24/u52.json"),helper=sha("m24/natural_fit.py"),teachers={},
               label="Privileged coefficients fitted to full Stella queries. Diagnostic only.")
    def encode(task,texts,z):
        t,meta = get_vectors("query_"+task)
        if meta["query_order"]!=hashlib.sha256(b"".join(s.encode()+b"\0" for s in texts)).hexdigest():
            raise ValueError("order")
        rec["teachers"][task] = meta["sha256"]
        raw = [e.ids for e in model.f.model.tok.encode_batch_fast(texts)]
        p,rows = representations(model.f,raw)
        out = {k:np.empty_like(p) for k in ARMS}
        for i,r in enumerate(rows):
            a,b = model.basis(r)
            combined = np.vstack([a,b])
            for k,x in zip(ARMS,(a,b,combined,combined),strict=True):
                delta = project(x,t[i].astype("d")-p[i],0. if k=="unregularized" else .25,i%257==0)
                out[k][i] = normalized(p[i]+delta)
        return dict(trim=p,**out)
    return encode


if __name__=="__main__":
    from public_eval import evaluate,TASKS
    evaluate("d17",load,[(k,b) for k in ARMS for b in ("trim","v1")]+[("joint",k) for k in ("lexical","isolated")])
    if read(Path("m24/u52.json"))["paired"]!=sha("m24/u52.npz"):
        raise ValueError("trim")
    with np.load("m24/d17.npz") as m,np.load("m24/u52.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(m[task+"_trim"],b[task+"_trim"])
