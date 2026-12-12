"""U25. Ordered third-degree tensor sketch and matched additive control."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.fft import irfft,rfft

from directions import norm
from omit_input import PARENT
from prepare import sha
from probe_scores import evaluate
from role_inputs import OUT,compact,training
from rule_scores import models
from rules import flatten,predict
from screen import TASKS,TextEmbedding

SEEDS = (20261211,20261212)
NAMES = ("sum","tensor")
REG = 256


def tables(seed,d=1024):
    rng = np.random.default_rng(seed)
    return rng.integers(0,d,size=(3,d)),rng.choice([-1.,1.],size=(3,d)).astype("f")


def project(regions,t):
    h,s = t
    a = np.zeros_like(regions)
    for i in range(3):
        order = np.argsort(h[i],kind="stable")
        dest,starts = np.unique(h[i,order],return_index=True)
        vals = regions[:,i].T[order]*s[i,order,None]
        a[:,i].T[dest] = np.add.reduceat(vals,starts,axis=0)
    return dict(sum=a.sum(1)*np.float32(1/np.sqrt(3)),tensor=irfft(rfft(a,axis=2).prod(1),n=a.shape[2],axis=1))


def regions(rows,w):
    eligible = np.array([i for i,row in enumerate(rows) if len(row)>=3],dtype=int)
    out = np.zeros((len(rows),3,w.shape[1]),"f")
    if len(eligible):
        data = [rows[i] for i in eligible]
        n = np.array(list(map(len,data)))[:,None]
        lengths = ((n+np.arange(2,-1,-1))//3).ravel()
        ids = np.concatenate(data)
        x = csr_matrix((np.ones(len(ids),"f"),ids,np.r_[0,lengths.cumsum()]),shape=(3*len(data),len(w)))
        out[eligible] = norm(x@w).reshape(len(data),3,-1)
    return out


def check():
    rng = np.random.default_rng(20261211)
    w = rng.normal(size=(13,8)).astype("f")
    rows = [list(range(n)) for n in range(14)]
    x = regions(rows,w)
    for j in range(3,14):
        for k,r in enumerate(np.array_split(rows[j],3)):
            np.testing.assert_allclose(norm(w[r].sum(0)),x[j,k],atol=1.e-6)
    for seed in SEEDS:
        h,s = tables(seed,8)
        r = project(x,(h,s))
        y = np.zeros((len(rows),8),"d")
        for i,j,k in np.ndindex(8,8,8):
            p = (h[0,i]+h[1,j]+h[2,k])%8
            y[:,p] += x[:,0,i]*x[:,1,j]*x[:,2,k]*(s[0,i]*s[1,j]*s[2,k])
        np.testing.assert_allclose(y,r["tensor"],atol=2.e-6)
        np.testing.assert_array_equal(r["tensor"][:3],0)
    print("sketch check passed",flush=True)


def fit():
    check()
    start = time.monotonic()
    inp = json.loads((OUT/"sketch_source.json").read_text())
    rows,y,info = training()
    _,w = compact()
    if (inp["script"]!=sha("m24/sketch_inputs.py") or inp["tokens"]!=sha(OUT/"tokens.npz") or info!=inp["source"]):
        raise ValueError("source")
    with np.load(OUT/"tokens.npz") as f:
        np.testing.assert_array_equal(f["weights"],w)
        np.testing.assert_array_equal(f["ids"],np.concatenate(rows))
        np.testing.assert_array_equal(np.diff(f["ptr"]),list(map(len,rows)))
    systems = {a+str(j):np.zeros((2,1024,1024),"d") for j in range(2) for a in NAMES}
    maps = list(map(tables,SEEDS))
    for i in range(0,len(rows),2048):
        x = regions(rows[i:i+2048],w)
        for j,t in enumerate(maps):
            for a,v in project(x,t).items():
                g,b = systems[a+str(j)]
                g += v.T@v
                b += v.T@y[i:i+2048]
        if i in (0,2048) or i%32768==0:
            print(i+len(x),time.monotonic()-start,flush=True)
    matrices = {}
    errors = {}
    for k,(g,b) in systems.items():
        g.flat[::1025] += REG
        beta = np.linalg.solve(g,b)
        errors[k] = float(np.linalg.norm(g@beta-b)/np.linalg.norm(b))
        if not errors[k]<1.e-8:
            raise ValueError("solve")
        matrices[k] = beta.astype("f")
    with (OUT/"sketch.npz").open("xb") as f:
        np.savez(f,**matrices)
    with (OUT/"sketch.json").open("x") as f:
        json.dump(dict(source=inp,script=sha(__file__),output=sha(OUT/"sketch.npz"),
                       seconds=time.monotonic()-start,errors=errors,seeds=SEEDS,penalty=REG),f,indent=2)


def load(rec):
    rec["sketch"] = meta = json.loads((OUT/"sketch.json").read_text())
    if meta["script"]!=sha(__file__) or meta["output"]!=sha(OUT/"sketch.npz"):
        raise ValueError("weights")
    with np.load(OUT/"sketch.npz") as f:
        weights = dict(f)
    tok,w = compact()
    enc = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(PARENT.resolve()),local_files_only=True)
    _,trees,_,old = models()
    def encode(task,texts,z):
        x = np.stack(list(enc.query_embed(texts,batch_size=64)))
        rows = [e.ids[1:-1] for e in tok.encode_batch_fast(texts)]
        x = norm(x+predict(trees["correction"],*flatten([e.ids for e in old.encode_batch_fast(texts)])))
        out = dict(wp64_rules=x)
        for i in range(0,len(rows),1024):
            u = regions(rows[i:i+1024],w)
            for j,seed in enumerate(SEEDS):
                for a,v in project(u,tables(seed)).items():
                    k = a+str(j)
                    if i==0:
                        out[k] = np.empty_like(x)
                    out[k][i:i+len(u)] = norm(x[i:i+len(u)]+v@weights[k])
        return out
    return encode


if __name__=="__main__":
    if sys.argv[1]=="fit":
        fit()
    elif sys.argv[1]=="score":
        evaluate("u25",load,[(a+j,b) for a in NAMES for j in ("0","1") for b in ("wp64_rules","v1")]+
                 [("tensor"+j,"sum"+j) for j in ("0","1")])
        with np.load("m24/u25.npz") as new,np.load("m24/compact_rule.npz") as ref:
            for task in TASKS:
                np.testing.assert_array_equal(new[task+"_wp64_rules"],ref[task+"_wp64_rules"])
    else:
        raise ValueError("mode")
