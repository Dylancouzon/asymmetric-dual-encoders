"""Borrow and reassemble directions perpendicular to the lexical span."""
import hashlib
import time

import numpy as np

from dev import evaluate, Pieces, normalized, sha
from natural_fit import load
from public_encoder import matrix
from public_words import N, OUT


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view("u1")).hexdigest()


def neighbors(t, keys, start):
    d = t[keys]
    out = []
    for i in range(0,len(t),128):
        s = t[i:i+128] @ d.T
        s[np.arange(i,i+len(s))[:,None] == keys] = -np.inf
        ix = np.argpartition(s, -24, axis=1)[:,-24:]
        out.append(np.sort(keys[ix], axis=1))
        if i in (0,896):
            print("neighbors",i+len(s),time.monotonic()-start)
    nn = np.vstack(out)
    if np.any(nn==np.arange(len(nn))[:,None]) or np.any(np.diff(nn,axis=1)<=0):
        raise ValueError("neighbors")
    return nn


def orthogonal(f, rows, check):
    x = rows.astype("d")
    gram = x@x.T
    coeff = np.linalg.pinv(gram, hermitian=True, rcond=1.e-11) @ (x@f.T)
    y = f - coeff.T@x
    y[np.linalg.norm(y,axis=1)<1.e-6] = 0
    y = normalized(y)
    if not np.isfinite(y).all() or abs(y@x.T).max()>1.e-5:
        raise ValueError("projection")
    if check:
        ref = f - (np.linalg.lstsq(x.T,f.T,rcond=1.e-6)[0].T@x)
        ref[np.linalg.norm(ref,axis=1)<1.e-6] = 0
        np.testing.assert_allclose(y,normalized(ref),atol=1.e-6)
    return y.astype("f")


class Facets:
    def __init__(self,p,start):
        self.w = p.w
        self.u = normalized(p.w)
        self.t = normalized(p.t-p.center)
        self.nn = neighbors(self.t,np.flatnonzero(p.category==0),start)
        self.bias = self.w[101]+self.w[102]

    def one(self,row,check=False):
        k,c = np.unique(row[1:-1],return_counts=True)
        n = len(k)
        if not 2 <= n <= 32:
            return None
        a = self.u[k]
        v = self.w[k]*np.sqrt(c.astype("f"))[:,None]
        strength = normalized(np.linalg.norm(v,axis=1))
        context = normalized(a.sum(0)-a)
        ix = self.nn[k]
        isolated = self.t[ix]
        score = np.einsum("ijk,ik->ij",isolated,context)
        linear = score-score.mean(1,keepdims=True)
        prob = np.exp((score-score.max(1,keepdims=True))/.04)
        prob /= prob.sum(1,keepdims=True)
        gates = np.stack([np.ones_like(score),linear,prob-1/24])
        def aggregate(values):
            pools = np.einsum("gij,ijh->gih",gates,values)
            return np.einsum("i,gih->gh",strength,normalized(pools))
        m,l,s = aggregate(isolated)
        b,h,r = aggregate(self.u[ix])
        f = np.stack([strength@self.t[k],m,b,l,s,h,r])
        x = np.vstack([a,normalized(self.bias)])
        return orthogonal(f,x,check)

    def equal(self,row,z):
        k,c = np.unique(row[1:-1],return_counts=True)
        if not 1 <= len(k) <= 32:
            return z
        v = self.w[k]*np.sqrt(c.astype("f"))[:,None]
        a = self.u[k]
        g = a@a.T + 2*np.eye(len(k),dtype="f")
        w = np.linalg.solve(g,np.full(len(k),3,"f")).clip(0)
        return normalized(self.bias+v.sum(0)+(w-1)@v)


def fit(model, rows, y, start):
    end = len(rows)-512
    g, b = np.zeros((7,7)), np.zeros(7)
    n = 0
    for base in range(0,end,128):
        seq = rows[base:base+128]
        z = normalized(matrix(seq,N)@model.w)
        for j,row in enumerate(seq):
            f = model.one(row,j==0)
            if f is None:
                continue
            g += f@f.T
            b += f@(y[base+j]-z[j])
            n += 1
        if base in (0,896,end-128):
            print("train",base+128,n,time.monotonic()-start)
    coeff = {}
    for name,ids in (("static",np.arange(3)),("context",np.arange(3,7)),("joint",np.arange(7))):
        vec = np.zeros(7,"f")
        vec[ids] = np.linalg.solve(g[np.ix_(ids,ids)]+.05*n*np.eye(len(ids)),b[ids])
        coeff[name] = vec
    z = normalized(matrix(rows[end:],N)@model.w)
    diagnostic = []
    for j,row in enumerate(rows[end:]):
        f = model.one(row)
        if f is None:
            continue
        z0 = z[j]
        diagnostic.append([y[end+j]@(normalized(z0+c@f)-z0) for c in coeff.values()])
    check = dict(zip(coeff,np.mean(diagnostic,axis=0).tolist()))
    print("heldout",check)
    return coeff, dict(train=n, check=len(diagnostic), cosine_gain=check,
                       weights={k:v.tolist() for k,v in coeff.items()})


def main():
    start = time.monotonic()
    raw, targets, _ = load()
    rows, y = raw[::8], targets[::8].copy()
    del raw, targets
    p = Pieces()
    model = Facets(p,start)
    coeff, meta = fit(model,rows,y,start)
    meta.update(source=sha(__file__), neighbors=digest(model.nn),
                isolated=sha(OUT/"isolated.npy"), targets=digest(y),
                rows=digest(np.concatenate(rows)), lengths=digest(np.array(list(map(len,rows)))),
                helpers={k:sha(k) for k in ("m27/pieces.py","m24/natural_fit.py",
                        "m24/public_encoder.py","m24/public_words.py")})
    del rows,y

    def encode(texts,z):
        out = {name:z.copy() for name in (*coeff,"equal","equal_static","equal_joint")}
        for i,r in enumerate(p.tok.encode_batch_fast(texts)):
            e = model.equal(r.ids,z[i])
            out["equal"][i] = out["equal_static"][i] = out["equal_joint"][i] = e
            f = model.one(r.ids)
            if f is None:
                continue
            for name,c in coeff.items():
                shift = c@f
                out[name][i] = normalized(z[i]+shift)
                if name!="context":
                    out["equal_"+name][i] = normalized(e+shift)
        return out

    evaluate("novel_target",encode,meta,[("joint","static"),("equal_joint","equal"),
             ("equal_joint","equal_static")],extra=True)
    print("elapsed",time.monotonic()-start)


if __name__ == "__main__":
    main()
