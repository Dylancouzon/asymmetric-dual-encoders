"""Capacity only. Never distribute the block cache or claim this as a deployable gain."""
import json
from pathlib import Path

import numpy as np

from blocks import DIR,TASKS,chunks,tokenize
from compare import SEED,bootstrap
from screen import load_task,exact
from universal import MODEL,TOK,base,sha


def pool(ids,w):
    idx,n = np.unique(ids,return_counts=True)
    return np.sqrt(n)@w[idx]


def prep(w):
    rec = json.loads((DIR/"meta.json").read_text())
    if rec["script"]!=sha("m24/blocks.py") or any(sha(DIR/k)!=v for k,v in rec["inputs"].items()):
        raise ValueError("changed inputs")
    allowed = set(map(tuple,json.loads((DIR/"allowed.json").read_text())))
    keys = list(map(tuple,json.loads((DIR/"keys.json").read_text())))
    t = np.load(DIR/"diagnostic.npy")
    lengths = np.empty(len(keys))
    perp = np.empty_like(t)
    for i,k in enumerate(keys):
        ids = [101,*k,102]
        lengths[i] = np.linalg.norm(pool(ids,w))
        a = w[np.unique(ids)].astype("d").T
        perp[i] = t[i]-a@np.linalg.lstsq(a,t[i],rcond=1e-10)[0]
    return rec,{k:i for i,k in enumerate(keys)},t*lengths[:,None],perp*lengths[:,None],allowed


def main():
    w = base()
    tok = tokenize()
    meta,lookup,teacher,perp,allowed = prep(w)
    rng = np.random.default_rng(SEED)
    report = dict(inputs=meta,script=sha(__file__),scorer=sha("m24/screen.py"),model=MODEL,
                  tokenizer=TOK,status="Exploratory ideal phrase coverage and training eligibility.",tasks={})
    means,boots,pairs = [],[],{}
    names = ("ideal_pool","ideal_residual","eligible_residual")
    for task in TASKS:
        d,texts,ids,gold,rec = load_task(task)
        bags = [e.ids for e in tok.encode_batch_fast(texts)]
        vectors,full,ntok,ncovered,nblock = [],[],[],[],[]
        for bag in bags:
            seq = chunks(bag[1:-1])
            if not seq:
                raise ValueError("empty query")
            ix = np.array([lookup[k] for k in seq])
            use = np.array([k in allowed for k in seq])
            ntok.append(len(bag)-2)
            ncovered.append(sum(len(k) for k in seq if k in allowed))
            full.append(use.all())
            nblock.append(len(seq))
            z = pool(bag,w)
            vectors.append(np.stack([z,teacher[ix].sum(0),z+perp[ix].sum(0),z+perp[ix[use]].sum(0)]))
        a = np.array(vectors,dtype="f").transpose(1,0,2)
        a = a/np.linalg.norm(a,axis=-1,keepdims=True)
        half = "source" if task in ("squad","esci") else "forums"
        ref = Path(f"m24/u1_{half}.npz")
        with np.load(ref) as f:
            if ids!=f[task+"_qids"].tolist():
                raise ValueError("identity")
            hits = np.unpackbits(f[task+"_v1"],axis=1)[:,:10]
            discount = 1/np.log2(np.arange(2,12))
            baseline = (hits@discount)/discount.cumsum()[f[task+"_ideal_count"]-1]
        single = np.array(nblock)==1
        row = dict(n=len(ids),one_block=int(single.sum()),full_queries=int(sum(full)),
                   token_coverage=sum(ncovered)/sum(ntok),ref=sha(ref),docs=rec["sha256"],scores={})
        vals = []
        for name,v in zip(("v1",*names),a,strict=True):
            found,score = exact(v,d,gold)
            if name=="v1":
                row["baseline_changes"] = int((found!=hits).any(1).sum())
                continue
            pairs[task+"_"+name] = np.packbits(found,axis=1)
            diff = score-baseline
            row["scores"][name] = dict(delta=diff.mean(),single=diff[single].mean(),
                                       multiple=diff[~single].mean())
            vals.append(diff)
        delta = np.column_stack(vals)
        means.append(delta.mean(0))
        boots.append(bootstrap(task,ids,delta,rng)[1])
        report["tasks"][task]=row
        print(task,row["token_coverage"],row["full_queries"],delta.mean(0),flush=True)
    ci = np.percentile(np.mean(boots,axis=0),[2.5,97.5],axis=0)
    report["macro"] = {k:[v,*ci[:,i]] for i,(k,v) in enumerate(zip(names,np.mean(means,axis=0)))}
    print(report["macro"])
    with Path("m24/blocks.npz").open("xb") as f:
        np.savez_compressed(f,**pairs)
    report["paired"] = sha("m24/blocks.npz")
    with Path("m24/blocks.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
