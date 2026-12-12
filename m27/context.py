"""R2 to R5. Geometry, order, and ambiguity on the released tokenizer."""
from pathlib import Path
import hashlib
import time

import numpy as np
from scipy.sparse import csr_matrix

from dev import evaluate, Pieces, normalized, sha, read
from natural_fit import load
from prepare import get_vectors
from public_encoder import matrix
from public_words import N, OUT


def pair(x):
    prefix = x.cumsum(0)-x
    gram = prefix.T@x
    i,j = np.triu_indices(x.shape[1],1)
    return normalized(gram[i,j]-gram[j,i]), normalized(gram[i,j]+gram[j,i])


def check():
    x = np.random.default_rng(74).normal(size=(7,24))
    forward, control = pair(x)
    rev, same = pair(x[::-1])
    np.testing.assert_allclose(forward,-rev,atol=1e-12)
    np.testing.assert_allclose(same,control,atol=1e-12)
    manual = sum(np.outer(v,w) for i,v in enumerate(x) for w in x[i+1:])
    np.testing.assert_allclose(forward,normalized((manual-manual.T)[np.triu_indices(24,1)]),atol=1e-12)
    g = np.array([[1,1,0],[1,1,0],[0,0,1]])
    np.testing.assert_allclose(np.linalg.solve(g+2*np.eye(3),np.full(3,3)),[.75,.75,1])


def ridge(x, y):
    g = x.T@x
    g.flat[::len(g)+1] += np.trace(g)/len(g)
    return np.linalg.solve(g,x.T@y)


def context(rows, t, u):
    terms, sims, scale = [], [], []
    for row in rows:
        keys = np.unique(row[1:-1])
        if not len(keys):
            raise ValueError("empty context in pilot")
        a = u[keys]
        other = normalized(a.sum(0)-a)
        sims.append((t[keys]*other).sum(1))
        terms.append(keys)
        scale.append(np.full(len(keys),len(keys)**-.5,"f"))
    ptr = np.cumsum([0]+list(map(len,terms)))
    return np.concatenate(terms), np.concatenate(sims), np.concatenate(scale), ptr


def experiment():
    start = time.monotonic()
    check()
    p = Pieces()
    u, t = normalized(p.w), normalized(p.t-p.center)
    d, info = get_vectors("lex_doc")
    if info != read(Path("m24/u1_source.json"))["manifest"]["inputs"]["lex_doc"]:
        raise ValueError("document probes")
    shift = p.t-d
    shift -= shift[999:].mean(0)
    raw, target, _ = load()
    rows, y = raw[::4], target[::4].copy()
    del raw,target
    y -= normalized(matrix(rows,N)@p.w)
    projection = np.random.default_rng(27).normal(size=(1024,24)).astype("f")
    codes = normalized(u@projection)
    for n in (128,1024,len(rows)):
        a,b = map(np.stack,zip(*(pair(codes[r[1:-1]]) for r in rows[:n])))
        ordered, symmetric = ridge(a,y[:n]), ridge(b,y[:n])
        keys, sim, sc, ptr = context(rows[:n], t, u)
        print("features",n,len(keys),time.monotonic()-start)
    threshold = np.bincount(keys,weights=sim,minlength=N)/np.maximum(np.bincount(keys,minlength=N),1)
    high = sim > threshold[keys]

    def sparse(mask):
        return csr_matrix((sc*mask,keys,ptr),shape=(len(rows),N))

    def mean(m):
        return (m.T@y)/(m.multiply(m).sum(0).A1[:,None]+8)

    base = mean(sparse(np.ones(len(keys),"f")))
    contrast = (mean(sparse(high))-mean(sparse(~high)))*.5
    meta = dict(source=sha(__file__), probes=info, isolated=sha(OUT/"isolated.npy"),
                job=sha("work/m24/natural/job.json"),targets=sha("work/m24/natural/probe.json"),
                n=len(rows), weights=[hashlib.sha256(v.tobytes()).hexdigest()
                                      for v in (ordered,symmetric,threshold,base,contrast)])
    print("trained",time.monotonic()-start)

    def encode(texts, z):
        seq = [e.ids for e in p.tok.encode_batch_fast(texts)]
        a,b = map(np.stack,zip(*(pair(codes[r[1:-1]]) for r in seq)))
        out = dict(area=normalized(z+a@ordered),symmetric=normalized(z+b@symmetric))
        keys,sim,sc,ptr = context(seq,t,u)
        coef = np.where(sim>threshold[keys],sc,-sc)
        def pool(weight, table):
            return csr_matrix((weight,keys,ptr),shape=(len(seq),N))@table
        out.update(mean=normalized(z+pool(sc,base)),sense=normalized(z+pool(coef,contrast)))
        out.update(equal=z.copy(),role=z.copy(),partial=z.copy())
        eye = np.eye(32,dtype="f")
        for i,row in enumerate(seq):
            k,c = np.unique(row[1:-1],return_counts=True)
            if not 1 <= len(k) <= 32:
                continue
            v = p.w[k]*np.sqrt(c.astype("f"))[:,None]
            raw = p.w[101]+p.w[102]+v.sum(0)
            g = u[k]@u[k].T+2*eye[:len(k),:len(k)]
            w = np.linalg.solve(g,np.full(len(k),3,"f")).clip(0)
            out["equal"][i] = normalized(raw+(w-1)@v)
            for name,weight in (("role",np.ones_like(w)),("partial",w)):
                delta = (weight*np.linalg.norm(v,axis=1))@shift[k]
                delta *= min(1,.15*np.linalg.norm(raw)/max(np.linalg.norm(delta),1.e-9))
                out[name][i] = normalized(raw+delta)
        return out
    evaluate("context",encode,meta,[("area","symmetric"),("sense","mean"),("partial","role")],extra=True)


if __name__ == "__main__":
    experiment()
