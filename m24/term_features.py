"""U56. Training features for per-term coefficients. No diagnostic targets."""
from collections import Counter
from functools import lru_cache
import time
from pathlib import Path
import numpy as np

from active_basis import Active
from natural_fit import representations,load
from public_words import read,save,sha,N,inventory
from forms import inputs,OUT as WORDS
from quad import OUT as SHUFFLE

OUT = WORDS.parent/"term_features"
SEED = 20261230
STEP = 4096


def versions():
    return {k:sha("m24/"+k+".py") for k in ("term_features","active_basis","natural_fit","natural_input",
                                             "public_encoder","forms_scores","forms","public_words")}


class Features:
    def __init__(self):
        self.source = Active()
        f = self.f = self.source.f
        x,c,ptr,ids = inventory()
        self.counts = np.zeros(f.n+len(f.extra),"f")
        self.counts[x] = c
        _,a,b,cat = inputs()
        labels = f.model.labels
        width = np.asarray([len(s.removeprefix("##")) for s in labels],"i4")
        self.length = np.r_[width,np.add.reduceat(width[ids],ptr[:-1]),np.add.reduceat(width[b],a[:-1])]
        self.pieces = np.r_[np.ones(N,"i4"),np.diff(ptr),np.diff(a)]
        self.category = np.r_[[0 if k.isascii() and k.isalpha() else 1 if k.startswith("##") else 2
                               for k in labels],np.full(len(ptr)-1,3),cat+4]
        self.wh = {f.model.tok.token_to_id(s) for s in "what how why when where which who whose whom".split()}
        self.mark = f.model.tok.token_to_id("?")
        if len(self.pieces)!=len(self.counts) or len(self.category)!=len(self.pieces):
            raise ValueError("terms")

    @lru_cache(maxsize=24576)
    def item(self,k):
        w,t = self.source.item(k)
        y = t-self.source.center
        a,b = np.linalg.norm(w),np.linalg.norm(y)
        u,v = w/max(a,1.e-9),y/max(b,1.e-9)
        return u,v,np.r_[np.float32(a),np.float32(b),u@v,self.length[k],self.pieces[k],
                           self.category[k],self.counts[k],u[:8],v[:8]].astype("f")

    def one(self,row,p):
        seq = row[1:-1]
        keys = sorted(set(seq))
        if not keys:
            raise ValueError("empty training/evaluation query")
        n = len(keys)
        a,b,static = map(np.stack,zip(*(self.item(k) for k in keys)))
        pos = {k:i for i,k in enumerate(keys)}
        order = [pos[k] for k in seq]
        first = np.array([order.index(k) for k in range(n)])
        last = len(order)-1-np.array([order[::-1].index(k) for k in range(n)])
        loc = np.arange(n)
        left = np.asarray(order)[np.maximum(first-1,0)]
        right = np.asarray(order)[np.minimum(last+1,len(order)-1)]
        query = [len(seq),n,int(seq[0] in self.wh),int(seq[-1]==self.mark),self.pieces[seq].sum(),
                 self.pieces[seq].max(),static[:,0].mean(),static[:,0].max()]
        dynamic = [static,np.broadcast_to(query,(n,len(query))),np.bincount(order),first,
                   len(seq)-1-last,first/len(seq),last/len(seq)]
        with np.errstate(all="ignore"):
            for matrix in (a,b):
                g = matrix@matrix.T
                np.fill_diagonal(g,0)
                dynamic.extend([matrix@p,g.sum(1),g.max(1),g.min(1),g[loc,left],g[loc,right],
                                g[:,order[0]],g[:,order[-1]]])
            cross = a@b.T
            dynamic.extend([cross.sum(1),cross.sum(0),cross[loc,left],cross[loc,right]])
        features = np.column_stack(dynamic).astype("f")
        if not np.isfinite(features).all():
            raise ValueError("feature")
        return features,a,b


def target(a,b,y,check):
    x = np.vstack([a,b]).astype("d")
    with np.errstate(all="ignore"):
        coef = np.linalg.solve(x@x.T+.25*np.eye(len(x)),x@y)
    if check:
        ref = np.linalg.lstsq(np.vstack([x.T,.5*np.eye(len(x))]),np.r_[y,np.zeros(len(x))],rcond=1.e-10)[0]
        np.testing.assert_allclose(coef,ref,atol=1.e-7)
    return coef.reshape(2,-1).T.astype("f")


def prepare():
    start = time.monotonic()
    rows,t,meta = load()
    model = Features()
    meta.update(helpers=versions(),forms=sha(WORDS/"fit.json"),weighted=sha(SHUFFLE/"weighted.safetensors"),
                shards=[],n=len(rows),seed=SEED)
    OUT.mkdir(exist_ok=True)
    stamp = OUT/"input.json"
    if not stamp.exists():
        save(stamp,meta)
    if read(stamp)!=meta:
        raise ValueError("resume")
    count = 0
    for i in range(0,len(rows),STEP):
        file = OUT/f"term{i}.npz"
        mfile = file.with_suffix(".json")
        if not mfile.exists():
            p,lex = representations(model.f,rows[i:i+STEP])
            xs,ys,isodd = [],[],[]
            for j,r in enumerate(lex):
                h,a,b = model.one(r,p[j])
                y = target(a,b,t[i+j].astype("d")-p[j],j%512==0)
                if j<2:
                    aa,bb = model.source.basis(r)
                    np.testing.assert_allclose(a,aa,atol=1.e-6)
                    np.testing.assert_allclose(b,bb,atol=1.e-6)
                xs.append(h)
                ys.append(y)
                isodd.extend([(i+j)%2]*len(h))
            with file.open("xb") as f:
                np.savez(f,x=np.vstack(xs),y=np.vstack(ys),half=np.asarray(isodd,"i1"))
            save(mfile,dict(stamp=sha(stamp),sha=sha(file),n=len(isodd)))
        info = read(mfile)
        if sha(stamp)!=info["stamp"] or sha(file)!=info["sha"]:
            raise ValueError("features")
        meta["shards"].append(info)
        count+=info["n"]
        if i<2*STEP or (i//STEP+1)%4==0:
            print("terms",i+STEP,count,time.monotonic()-start,flush=True)
        if time.monotonic()-start>900:
            raise RuntimeError("budget")
    save(OUT/"data.json",dict(meta,terms=count,seconds=time.monotonic()-start))


if __name__=="__main__":
    prepare()
