"""U27. Remove the need to look up an entire word pair using two crossed effects."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix

from dict_scores import SMALL,validated,parent,OUT
from directions import norm
from probe_scores import evaluate
from screen import TASKS
from universal import sha

REG = 8


def quantize(v):
    s = np.maximum(np.abs(v).max(1),1.e-9)/127
    q = np.rint(v/s[:,None]).clip(-127,127).astype("i1")
    return q,s


def fit(pairs,n,q,s):
    width = q.shape[1]
    adj = csr_matrix((np.ones(len(q),"f"),pairs.T),shape=(n,n))
    if adj.nnz!=len(q):
        raise ValueError("duplicates")
    both = [adj,adj.T.tocsr()]
    counts = [np.asarray(a.sum(1)) for a in both]
    totals = [np.zeros((n,width),"f") for _ in both]
    energy = 0.
    for i in range(0,len(q),8192):
        part = pairs[i:i+8192]
        v = q[i:i+8192]*s[i:i+8192,None]
        energy += (v*v).sum(dtype="d")
        for j in range(2):
            np.add.at(totals[j],part[:,j],v)
    target = totals[0].sum(0,dtype="d")
    effects = [np.zeros_like(a) for a in totals]
    bias = (target/len(q)).astype("f")
    objectives = [float(energy-(bias@target))]
    for epoch in range(8):
        for j in range(2):
            cross = both[j]@effects[1-j]
            effects[j][:] = totals[j]
            effects[j] -= cross
            effects[j] -= counts[j]*bias
            effects[j] /= counts[j]+REG
        linear = sum((a*b).sum(0,dtype="d") for a,b in zip(effects,counts))
        bias = ((target-linear)/len(q)).astype("f")
        value = energy-2*bias@target+len(q)*(bias.astype("d")@bias)+2*bias@linear
        value += 2*(effects[1]*cross).sum(dtype="d")
        for v,t,c in zip(effects,totals,counts,strict=True):
            value += (v*v*(c+REG)-2*v*t).sum(dtype="d")
        if value>objectives[-1]+1.e-6*energy or not np.isfinite(value) or value<0:
            raise ValueError("objective")
        objectives.append(float(value))
        if n>100:
            print("epoch",epoch+1,value/energy,flush=True)
    return effects,bias,objectives


def check():
    p = np.array([[0,1],[0,3],[3,1],[1,0],[1,3],[2,3]],dtype="i4")
    q = np.arange(len(p)*8,dtype="i1").reshape(len(p),8)
    s = np.linspace(.03,.1,len(p),dtype="f")
    eff,b,loss = fit(p,5,q,s)
    d = eff[0][p[:,0]]+eff[1][p[:,1]]+b-q*s[:,None]
    total = (d*d).sum()+REG*sum((a*a).sum() for a in eff)
    np.testing.assert_allclose(total,loss[-1],rtol=1.e-5)
    print("direct loss check passed",flush=True)


def load(rec):
    check()
    words,pairs,q,s = validated(rec)
    rec.update(script=sha(__file__),loader=sha("m24/dict_scores.py"),penalty=REG,coverage={})
    eff,b,rec["loss"] = fit(pairs,len(words),q,s)
    a,x = quantize(eff[0])
    d,y = quantize(eff[1])
    del eff
    path = OUT/"marginal.npz"
    with path.open("xb") as f:
        np.savez(f,left=a,left_scale=x,right=d,right_scale=y,bias=b)
    rec.update(weights=sha(path),bytes=path.stat().st_size)
    lookup = {k:j for j,k in enumerate(words)}
    known = {tuple(row):j for j,row in enumerate(pairs[:SMALL])}
    inputs = parent()
    def encode(task,texts,z):
        raw,rows = inputs(texts)
        v = {name:np.zeros_like(raw) for name in ["ordered","tied","hybrid","small"]}
        both,edges = 0,0
        zero = np.zeros(1024,"f")
        def left(i):
            return zero if i is None else a[i]*x[i]
        def right(i):
            return zero if i is None else d[i]*y[i]
        for i,row in enumerate(rows):
            ids = [lookup.get(g) for g in row]
            if len(row)<2:
                continue
            for u,w in zip(ids,ids[1:]):
                j = known.get((u,w))
                edges+=1
                both+=int(u is not None and w is not None)
                pair = b+left(u)+right(w)
                v["ordered"][i] += pair
                v["tied"][i] += .5*(pair+(b+left(w)+right(u)))
                v["hybrid"][i] += pair if j is None else q[j]*s[j]
                if j is not None:
                    v["small"][i] += q[j]*s[j]
            for k in v:
                v[k][i] = v[k][i]/(2*np.sqrt(len(row)-1))
        rec["coverage"][task] = dict(both=both,edges=edges)
        return dict(wp64_rules=norm(raw),**{k:norm(raw+t) for k,t in v.items()})
    return encode


if __name__=="__main__":
    evaluate("u27",load,[(a,b) for a in ("ordered","tied","hybrid") for b in ("wp64_rules","v1")]+
             [("ordered","tied"),("hybrid","small"),("hybrid","ordered")])
    with np.load("m24/u27.npz") as new,np.load("m24/u26.npz") as ref:
        for task in TASKS:
            for a in ("wp64_rules","small"):
                np.testing.assert_array_equal(new[task+"_"+a],ref[task+"_"+a])
