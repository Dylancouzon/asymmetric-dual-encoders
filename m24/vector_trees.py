"""U34. One set of binary paths selects full vector-valued residuals."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from directions import norm
from omit_input import PARENT
from probe_scores import evaluate
from role_inputs import training,compact,OUT as SOURCE
from rules import predict,flatten
from rule_scores import models
from screen import TextEmbedding,TASKS
from universal import ROOT,sha

OUT = ROOT/"vector_trees"
SEED = 20261214
ARMS = ("literal","semantic")
LITERAL = 2048+512+32
TREES = 32
DEPTH = 6
LEAVES = 1<<DEPTH
SAMPLES = 32768
PENALTY = 128


def features(rows,terms,codes):
    pos = {k:i for i,k in enumerate(terms)}
    ids = []
    ptr = [0]
    for r in rows:
        ids.extend(pos[k] for k in r if k in pos)
        for i,k in enumerate((r[0],r[-1]) if r else ()):
            if pos.get(k,256)<256:
                ids.append(2048+256*i+pos[k])
        ids.append(2560+min(len(r),31))
        ids.extend(j for k in r for j in codes[k])
        ptr.append(len(ids))
    x = csr_matrix((np.ones(len(ids),"f"),np.asarray(ids,"i4"),np.asarray(ptr,"i4")),
                   shape=(len(rows),LITERAL+256))
    x.sum_duplicates()
    x.data.fill(1)
    return x


def best(x,y):
    n = len(y)
    count = np.bincount(x.indices,minlength=x.shape[1])
    valid = (count>=32)&(n-count>=32)
    if not valid.any():
        return -1
    a = x.T@y-count[:,None]*y.mean(0)
    score = (a*a).sum(1)/np.maximum(1,count*(n-count))
    return int(np.argmax(np.where(valid,score,-1)))


def grow(x,y):
    tests = np.full(LEAVES,-1,"i4")
    output = np.zeros((LEAVES,y.shape[1]),"f")
    def visit(node,ids):
        if len(ids)==0:
            return
        k = -1 if node>=LEAVES else best(x[ids],y[ids])
        if k<0:
            while node<LEAVES:
                node *= 2
            output[node-LEAVES] = y[ids].mean(0)
            return
        tests[node] = k
        flag = x[ids,k].toarray().ravel().astype(bool)
        visit(node*2,ids[~flag])
        visit(node*2+1,ids[flag])
    visit(1,np.arange(len(y)))
    return tests,output


def leaves(x,tests):
    i = np.arange(x.shape[0])
    nodes = np.ones(x.shape[0],"i4")
    for _ in range(DEPTH):
        k = tests[nodes]
        flag = np.asarray(x[i,np.maximum(k,0)]).ravel()>0
        nodes = nodes*2+((k>=0)&flag)
    return nodes-LEAVES


def design(index):
    n,t = index.shape
    cols = (index+LEAVES*np.arange(t,dtype="i4")).ravel()
    return csr_matrix((np.ones(len(cols),"f"),cols,np.arange(n+1,dtype="i4")*t),shape=(n,t*LEAVES))


def ridge(index,y):
    x = design(index)
    g = (x.T@x).toarray().astype("d")
    g.flat[::len(g)+1] += PENALTY
    b = np.zeros((g.shape[0],y.shape[1]),"d")
    for start in range(0,len(y),8192):
        b += x[start:start+8192].T@y[start:start+8192]
    w = solve(g,b,assume_a="pos").astype("f")
    err = float(np.linalg.norm(g@w-b)/np.linalg.norm(b))
    if err>1.e-5 or not np.isfinite(err):
        raise ValueError("ridge")
    return w,err


def check():
    rng = np.random.default_rng(8)
    a = (rng.random((512,24))<.25).astype("f")
    x = csr_matrix(a)
    y = rng.normal(size=(512,16)).astype("f")+a[:,9,None]
    losses = []
    for b in a.T:
        losses.append(sum(((v-v.mean(0))**2).sum() for v in (y[b==0],y[b==1])))
    assert best(x,y)==int(np.argmin(losses))
    t,p = grow(x,y)
    l = leaves(x,t)
    for i in np.unique(l):
        np.testing.assert_allclose(p[i],y[l==i].mean(0),atol=1.e-6)
    idx = np.stack([l,l[::-1]],axis=1)
    w,_ = ridge(idx,y)
    d = np.hstack([np.eye(LEAVES)[z] for z in idx.T])
    np.testing.assert_allclose(w,np.linalg.solve(d.T@d+PENALTY*np.eye(d.shape[1]),d.T@y),atol=1.e-6)
    print("split and regression checks passed",flush=True)


def fit():
    check()
    rows,y,info = training()
    ref = json.loads(Path("m24/u24.json").read_text())
    if info!=ref["job"]["inputs"] or sha(SOURCE/"codes.npz")!=ref["job"]["codes"]:
        raise ValueError("training")
    OUT.mkdir(exist_ok=False)
    start = time.monotonic()
    terms = Counter(k for r in rows for k in r)
    terms = sorted(terms,key=lambda k:(-terms[k],k))[:2048]
    with np.load(SOURCE/"codes.npz") as f:
        codes = LITERAL+f["dims"][:,:2]+128*(f["values"][:,:2]<0).astype("i4")
    full = features(rows,terms,codes.tolist())
    del rows
    center = y.mean(0)
    g = y.T@y-len(y)*np.outer(center,center)
    _,v = np.linalg.eigh(g)
    low = y@v[:,-16:]
    rec = dict(script=sha(__file__),u24=sha("m24/u24.json"),seed=SEED,trees=TREES,depth=DEPTH,
               samples=SAMPLES,penalty=PENALTY,models={})
    for arm in ARMS:
        x = full[:,:LITERAL] if arm=="literal" else full
        rng = np.random.default_rng(SEED)
        resid = low.copy()
        tests = []
        index = []
        for j in range(TREES):
            idx = rng.choice(len(y),SAMPLES,replace=False)
            t,p = grow(x[idx],resid[idx])
            l = leaves(x,t)
            resid -= .5*p[l]
            tests.append(t)
            index.append(l)
            if j in (0,1) or j%8==7:
                print(arm,j+1,np.linalg.norm(resid)/np.linalg.norm(low),time.monotonic()-start,flush=True)
        w,err = ridge(np.stack(index,axis=1),y)
        path = OUT/(arm+".npz")
        with path.open("xb") as f:
            np.savez(f,terms=np.asarray(terms),codes=codes,tests=np.stack(tests),w=w)
        rec["models"][arm] = dict(sha=sha(path),bytes=path.stat().st_size,error=err,
                                   semantic=int((np.stack(tests)>=LITERAL).sum()))
        print(arm,"fit",rec["models"][arm],time.monotonic()-start,flush=True)
    with (OUT/"receipt.json").open("x") as f:
        json.dump(rec,f,indent=2)


def load(rec):
    info = json.loads((OUT/"receipt.json").read_text())
    if info["script"]!=sha(__file__) or info["u24"]!=sha("m24/u24.json"):
        raise ValueError("source")
    rec["fit"] = info
    arms = {}
    for k,r in info["models"].items():
        path = OUT/(k+".npz")
        if sha(path)!=r["sha"]:
            raise ValueError("weight")
        with np.load(path) as f:
            arms[k] = (f["terms"].tolist(),f["codes"].tolist(),f["tests"],f["w"])
    tok,_ = compact()
    enc = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(PARENT.resolve()),local_files_only=True)
    _,rules,_,old = models()
    def encode(task,texts,z):
        q = np.stack(list(enc.query_embed(texts,batch_size=64)))
        rows = [e.ids[1:-1] for e in tok.encode_batch_fast(texts)]
        base = norm(q+predict(rules["correction"],*flatten([e.ids for e in old.encode_batch_fast(texts)])))
        out = dict(wp64_rules=base)
        for k,(terms,codes,tests,w) in arms.items():
            x = features(rows,terms,codes)
            idx = np.stack([leaves(x,t) for t in tests],axis=1)
            delta = design(idx)@w
            for i,row in enumerate(rows[:32]):
                bits = set(x[i].indices.tolist())
                val = np.zeros(1024,"f")
                for j,t in enumerate(tests):
                    n = 1
                    while n<LEAVES:
                        n = n*2+int(t[n] in bits)
                    val += w[j*LEAVES+n-LEAVES]
                np.testing.assert_allclose(delta[i],val,atol=1.e-6)
            out[k] = norm(base+delta)
        return out
    return encode


if __name__=="__main__":
    if sys.argv[1]=="fit":
        fit()
    elif sys.argv[1]=="check":
        check()
    elif sys.argv[1]=="score":
        evaluate("u34",load,[(a,b) for a in ARMS for b in ("wp64_rules","v1")]+[("semantic","literal")])
        with np.load("m24/u34.npz") as new,np.load("m24/u24.npz") as ref:
            for task in TASKS:
                np.testing.assert_array_equal(new[task+"_wp64_rules"],ref[task+"_wp64_rules"])
