"""U6. Learn query-dependent directions with a fixed number of extra lookups."""
import json
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from compare import SEED, bootstrap
from overlap import BANKS, flags, index
from prepare import ROOT, get_vectors, sha
from screen import TASKS, exact, load_task
from universal import BASE, MODEL, TOK, base

PACK = ROOT/"u6"
ARMS = ("mean","bag","ordered")
RIDGE = 256.


def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-9)


def query_ids(texts):
    t = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    t.enable_truncation(max_length=512)
    t.no_padding()
    return [e.ids for e in t.encode_batch_fast(texts)]


def train_data(record):
    dev = index()
    report = json.loads(Path("m24/overlap.json").read_text())
    targets,inputs = [],[]
    for tag,name in BANKS.items():
        p = ROOT/name
        keep,counts = flags(tag,dev)
        m = json.loads((p/"meta.json").read_text())
        if counts!=report["sets"][tag] or sha(p/"queries.npy")!=m["queries"]["sha"]:
            raise ValueError("cache mismatch")
        q = (json.loads((p/"questions.json").read_text()) if tag=="u4"
             else json.loads((p/"pairs.json").read_text())[0])
        if hashlib.sha256(b"".join(s.encode()+b"\0" for s in q)).hexdigest()!=m["queries"]["order"]:
            raise ValueError("teacher order")
        inputs.extend(s for s,k in zip(q,keep,strict=True) if k)
        targets.append(np.load(p/"queries.npy")[keep])
        record[tag] = counts
    return query_ids(inputs),np.vstack(targets)


def outside(w,ids,t):
    out = np.empty_like(t)
    for i,bag in enumerate(ids):
        a = w[np.unique(bag)].astype("d").T
        out[i] = t[i]-a@np.linalg.lstsq(a,t[i],rcond=1e-10)[0]
        if i%5000==0:
            print("targets",i,flush=True)
    return out


def keys(ids,codes,ordered):
    # Sum projected row codes using the v1 repetition weights. No teacher or dense layer.
    flat = np.concatenate(ids)
    lengths = np.array(list(map(len,ids)))
    start = np.r_[0,lengths.cumsum()[:-1]]
    groups = np.repeat(np.arange(len(ids)),lengths)
    _,inv,c = np.unique(groups*len(codes)+flat,return_inverse=True,return_counts=True)
    data = codes[flat]/np.sqrt(c[inv].astype("f"))[:,None]
    if ordered:
        sign = np.sign(lengths[groups]-1-2*(np.arange(len(flat))-start[groups]))
        data[:,64:] *= sign[:,None]
    bits = (np.add.reduceat(data,start,axis=0)>0).reshape(len(ids),32,4)
    return (bits*np.array([1,2,4,8])).sum(2)+16*np.arange(32)


def fit(indices,residual):
    row = np.repeat(np.arange(len(indices)),32)
    x = csr_matrix((np.ones(len(row),"d"),(row,indices.ravel())),shape=(len(indices),512))
    return solve((x.T@x).toarray()+RIDGE*np.eye(512),x.T@residual,assume_a="pos").astype("f")


def build(w):
    PACK.mkdir(exist_ok=False)
    info = {}
    ids,t = train_data(info)
    residual = outside(w,ids,t)
    rng = np.random.default_rng(SEED)
    proj = w@rng.standard_normal((1024,128),dtype="f")
    codes = np.rint(proj*(22/np.std(proj))).clip(-127,127).astype("i1")
    out = dict(codes=codes,mean=residual.mean(0))
    for arm in ("bag","ordered"):
        coef = fit(keys(ids,codes,arm=="ordered"),residual)
        scale = np.maximum(1e-12,np.abs(coef).max(axis=1,keepdims=True))/127
        out[arm] = np.rint(coef/scale).clip(-127,127).astype("i1")
        out[arm+"_scale"] = scale
    np.savez(PACK/"extra.npz",**out)
    return dict(inputs=info,n=len(ids),ridge=RIDGE,seed=SEED,extra=sha(PACK/"extra.npz"),
                extra_bytes=(PACK/"extra.npz").stat().st_size)


def infer(ids,w,model):
    z = []
    for bag in ids:
        i,c = np.unique(bag,return_counts=True)
        z.append((w[i]*np.sqrt(c.astype("f"))[:,None]).sum(0))
    z = norm(np.stack(z))
    yield "v1",z
    yield "mean",norm(z+model["mean"])
    for arm in ("bag","ordered"):
        ix = keys(ids,model["codes"],arm=="ordered")
        correction = (model[arm][ix]*model[arm+"_scale"][ix]).sum(1)
        yield arm,norm(z+correction)


def main():
    w = base()
    rec = dict(status="Exploratory query lookup prototype. No online teacher.",
               model=MODEL,tokenizer=TOK,script=sha(__file__),overlap=sha("m24/overlap.json"),
               scorer=sha("m24/screen.py"),training=build(w),tasks={})
    with np.load(PACK/"extra.npz") as f:
        model = dict(f)
    rng = np.random.default_rng(SEED)
    points,samples,pairs = [],[],{}
    for task in TASKS:
        d,texts,ids,gold,meta = load_task(task)
        predictions = list(infer(query_ids(texts),w,model))
        t,teacher = get_vectors("query_"+task)
        if hashlib.sha256(b"".join(s.encode()+b"\0" for s in texts)).hexdigest()!=teacher["query_order"]:
            raise ValueError("alignment")
        half = "source" if task in ("squad","esci") else "forums"
        ref = Path(f"m24/u1_{half}.npz")
        info = dict(docs=meta["sha256"],teacher=teacher["sha256"],ref=sha(ref),scores={})
        cols = []
        for arm,q in predictions:
            hits,score = exact(q,d,gold)
            if arm=="v1":
                with np.load(ref) as f:
                    if ids!=f[task+"_qids"].tolist() or not np.array_equal(np.packbits(hits,axis=1),f[task+"_v1"]):
                        raise ValueError("baseline mismatch")
                baseline = score
            else:
                cols.append(score-baseline)
                pairs[task+"_"+arm] = np.packbits(hits,axis=1)
            info["scores"][arm] = dict(ndcg=float(score.mean()),delta=float((score-baseline).mean()),
                                      cosine=float((q*t).sum(1).mean()))
        rec["tasks"][task] = info
        print(task,info["scores"],flush=True)
        delta = np.column_stack(cols)
        points.append(delta.mean(0))
        samples.append(bootstrap(task,ids,delta,rng)[1])
    mean = np.mean(points,axis=0)
    ci = np.percentile(np.mean(samples,axis=0),[2.5,97.5],axis=0)
    rec["macro"] = {k:[mean[i],*ci[:,i]] for i,k in enumerate(ARMS)}
    print(rec["macro"],flush=True)
    with Path("m24/u6.npz").open("xb") as f:
        np.savez_compressed(f,**pairs)
    rec["paired"] = sha("m24/u6.npz")
    with Path("m24/u6.json").open("x") as f:
        json.dump(rec,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
