"""D3. Teacher-assisted capacity diagnostics, prohibited for serving."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import nnls
from tokenizers import Tokenizer

from compare import SEED,DRAWS,bootstrap
from prepare import get_vectors,sha
from screen import exact,load_task,TASKS
from universal import BASE,MODEL,TOK,base

NAMES = ("nonnegative","signed","outside25","outside50","outside100","stella")


def normalized(x):
    return x/max(float(np.linalg.norm(x)),1.e-12)


def probe(bag,t,w):
    ids,count = np.unique(bag,return_counts=True)
    a = w[ids].astype("d").T
    z = normalized(a@np.sqrt(count))
    # Thin QR keeps the small NNLS problem in the exact original span.
    q,r = np.linalg.qr(a)
    coeff = q.T@t
    weights,_ = nnls(r,coeff,maxiter=10*len(ids))
    nonneg = a@weights
    projected = a@np.linalg.lstsq(r,coeff,rcond=1.e-10)[0]
    perp = t-projected
    if np.linalg.norm(nonneg)<1.e-9:
        nonneg = z
    if np.linalg.norm(projected)<1.e-9:
        raise ValueError("degenerate fit")
    if abs(perp@z)>1.e-6 or normalized(nonneg)@t+1.e-6<z@t:
        raise ValueError("bad projection")
    return np.stack([z,normalized(nonneg),normalized(projected),
                     *(normalized(z+k*perp) for k in (.25,.5,1.)),t])


def main(out):
    rng = np.random.default_rng(SEED)
    w = base()
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    rec = dict(status="Exploratory. Uses an online teacher. No deployable gains.",script=sha(__file__),
               model=MODEL,tokenizer=TOK,bootstrap=sha("m24/compare.py"),seed=SEED,draws=DRAWS,
               scorer=sha("m24/screen.py"),tasks={})
    points,samples,paired = [],[],{}
    for task in TASKS:
        d,texts,ids,gold,meta = load_task(task)
        t,teacher = get_vectors("query_"+task)
        h = hashlib.sha256()
        for text in texts:
            h.update(text.encode("utf-8","surrogatepass")+b"\0")
        if teacher["query_order"]!=h.hexdigest():
            raise ValueError("teacher alignment")
        bags = [e.ids for e in tok.encode_batch_fast(texts)]
        groups = defaultdict(list)
        for i,bag in enumerate(bags):
            groups[tuple(sorted(bag))].append(i)
        conflict = [ix for ix in groups.values() if len(ix)>1 and not set.intersection(*(set(gold[i]) for i in ix))]
        block = []
        for i,(bag,v) in enumerate(zip(bags,t,strict=True)):
            if i%2500==0:
                print(task,i,flush=True)
            block.append(probe(bag,v.astype("d"),w).astype("f"))
        vectors = np.stack(block,axis=1)
        del block
        half = "source" if task in ("squad","esci") else "forums"
        reference = Path(f"m24/u1_{half}.npz")
        with np.load(reference) as f:
            if f[task+"_qids"].tolist()!=ids:
                raise ValueError("reference order")
            original = np.unpackbits(f[task+"_v1"],axis=1)[:,:10]
            counts = f[task+"_ideal_count"]
            discount = 1/np.log2(np.arange(2,12))
            baseline = (original@discount)/np.cumsum(discount)[counts-1]
        info = dict(inputs=meta,teacher=teacher,ref=sha(reference),unique_bags=len(groups),
                    conflicts=len(conflict),affected=sum(map(len,conflict)),scores={})
        cols = []
        for name,v in zip(("v1",*NAMES),vectors,strict=True):
            hits,score = exact(v,d,gold)
            if name=="v1":
                info["reference_rank_changes"] = int((hits!=original).any(1).sum())
                score = baseline
            else:
                paired[task+"_"+name] = np.packbits(hits,axis=1)
                cols.append(score-baseline)
            info["scores"][name] = dict(ndcg=float(score.mean()),delta=float((score-baseline).mean()),
                                        cosine=float((v*t).sum(1).mean()))
        print(task,info["scores"],flush=True)
        rec["tasks"][task] = info
        delta = np.column_stack(cols)
        points.append(delta.mean(0))
        samples.append(bootstrap(task,ids,delta,rng)[1])
        del vectors
    mean = np.mean(points,axis=0)
    ci = np.percentile(np.mean(samples,axis=0),[2.5,97.5],axis=0)
    rec["macro"] = {k:[mean[i],*ci[:,i]] for i,k in enumerate(NAMES)}
    print(rec["macro"],flush=True)
    with out.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,**paired)
    rec["paired"] = sha(out.with_suffix(".npz"))
    with out.open("x") as f:
        json.dump(rec,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
