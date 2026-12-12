"""U8. Train trees on ranking errors and regress the remaining error on class pairs."""
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.special import expit, softmax, log_softmax

import listwise
import selective
from compare import SEED, DRAWS, bootstrap
from directions import norm, train_data
from overlap import BANKS, flags, index
from rule_scores import models
from rules import ROOT, fit, flatten, interpret, predict, sha
from screen import TASKS, exact, load_task, static
from universal import base

TEMP, K, RIDGE = 0.05, 64, 64.
OUT = ROOT/"u8"


def tangent(z,g):
    return g-z*(z*g).sum(1,keepdims=True)


def pair_grad(z,t,idx,d):
    def score(a):
        return np.einsum("ij,ij->i",a[idx],d)/TEMP
    gap = (1+expit(score(t)))/2-expit(score(z))
    count = np.bincount(idx,minlength=len(z))
    if (count==0).any():
        raise ValueError("missing pairs")
    g = np.zeros_like(z)
    np.add.at(g,idx,d*gap[:,None])
    return tangent(z,g/count.astype(z.dtype)[:,None])


def list_grad(z,t,y,d):
    p = softmax(t@d.T/TEMP,axis=1)/2
    p[np.arange(len(y)),y] += 0.5
    return tangent(z,(p-softmax(z@d.T/TEMP,axis=1))@d)


def check():
    rng = np.random.default_rng(SEED)
    z,t,d = [norm(rng.normal(size=(n,9))) for n in (3,3,7)]
    idx = np.array([0,0,1,1,1,1,2])
    y = np.array([2,6,1])
    def pairs(q):
        p = (1+expit(np.sum(t[idx]*d,axis=1)/TEMP))/2
        a = np.sum(norm(q)[idx]*d,axis=1)/TEMP
        return TEMP*np.sum((np.logaddexp(0,a)-p*a)/np.bincount(idx)[idx])
    def lists(q):
        l = log_softmax(norm(q)@d.T/TEMP,axis=1)
        return -TEMP*(np.sum(l*softmax(t@d.T/TEMP,axis=1))+l[np.arange(3),y].sum())/2
    errors = {}
    for f,g in [(pairs,pair_grad(z,t,idx,d)),(lists,list_grad(z,t,y,d))]:
        b = np.zeros_like(z)
        for pos in np.ndindex(z.shape):
            e = np.zeros_like(z)
            e[pos] = 1.e-6
            b[pos] = (f(z-e)-f(z+e))/2.e-6
        np.testing.assert_allclose(b,g,atol=1.e-8)
        errors[f.__name__] = float(np.abs(b-g).max())
    return errors


def targets(rec,w,bags,teacher):
    dev = index()
    z = []
    for bag in bags:
        i,c = np.unique(bag,return_counts=True)
        z.append(np.sqrt(c.astype("f"))@w[i])
    z = norm(np.stack(z))
    offset,grads = 0,[]
    for tag,name in BANKS.items():
        keep,counts = flags(tag,dev)
        if counts!=rec["inputs"][tag]:
            raise ValueError("different training set")
        part = slice(offset,offset+int(keep.sum()))
        offset = part.stop
        q,t = z[part],teacher[part]
        if tag=="u4":
            _,x,idx,d,full = selective.inputs()
            valid = keep[idx]
            g = pair_grad(q,t,(keep.cumsum()-1)[idx[valid]],d[valid])
        else:
            listwise.BANK = ROOT/name
            _,x,y,d,full = listwise.load()
            if len(d)!=2048:
                raise ValueError("bank size")
            g = list_grad(q,t,y[keep],d)
        np.testing.assert_array_equal(full[keep],t)
        np.testing.assert_allclose(norm(x[keep]@w),q,atol=1.e-6)
        scale = float(np.linalg.norm(t-q)/np.linalg.norm(g))
        rec["scales"][tag] = scale
        grads.append(g*scale)
        print("training targets",tag,len(q),scale,flush=True)
    if offset!=len(z):
        raise ValueError("alignment")
    return z,np.vstack(grads)


def clusters(w):
    v = norm(w)
    x = v[999:]
    centers = x[np.random.default_rng(SEED).choice(len(x),K,replace=False)]
    for _ in range(12):
        ids = (x@centers.T).argmax(1)
        sums = np.zeros_like(centers)
        np.add.at(sums,ids,x)
        centers = norm(sums)
    return (v@centers.T).argmax(1).astype("i4")


def keys(bag,codes):
    seq = [K,*(int(codes[i]) for i in bag[1:-1]),K+1]
    return sorted(set(a*(K+2)+b for a,b in zip(seq,seq[1:])))


def features(bags,codes):
    ids,ptr = [],[0]
    for bag in bags:
        ids.extend(keys(bag,codes))
        ptr.append(len(ids))
    return csr_matrix((np.ones(len(ids),"f"),ids,ptr),shape=(len(bags),(K+2)**2))


def lexical(bags):
    return {(a,b) for bag in bags for a,b in zip(bag[1:-2],bag[2:-1])}


def save(name,x,rec):
    p = OUT/(name+".npy")
    with p.open("xb") as f:
        np.save(f,x)
    rec["weights"][name] = dict(sha=sha(p),bytes=x.nbytes)
    return np.load(p)


def train(tree,rec):
    ids,t = train_data(rec["inputs"])
    w = base()
    z,g = targets(rec,w,ids,t)
    x,p = flatten(ids)
    smoke = fit(g[:512],x,p[:513])
    np.testing.assert_allclose(predict(smoke,x,p[:513])[0],interpret(smoke,ids[0]),atol=1.e-6)
    start = time.monotonic()
    rank = save("rank",fit(g,x,p),rec)
    print("trained",len(z),time.monotonic()-start,flush=True)
    for i in (0,31,len(ids)-1):
        np.testing.assert_allclose(predict(rank,*flatten([ids[i]]))[0],interpret(rank,ids[i]),atol=1.e-6)
    codes = save("classes",clusters(w),rec)
    a = features(ids,codes)
    gram = (a.T@a).toarray()
    gram.flat[::len(gram)+1]+=RIDGE
    residual = np.column_stack([t-z-predict(tree,x,p),g-predict(rank,x,p)])
    rhs = a.T@residual
    rows = solve(gram,rhs,assume_a="pos")
    rec["relative_error"] = float(np.linalg.norm(gram@rows-rhs)/np.linalg.norm(rhs))
    if rec["relative_error"]>1.e-4:
        raise ValueError("ridge fit")
    return rank,codes,save("pair",rows,rec),lexical(ids),set(a.indices)


def main():
    dest = Path("m24/u8.json")
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    OUT.mkdir(exist_ok=False)
    original,trees,fe,tok = models()
    tree = trees["correction"]
    u7 = json.loads(Path("m24/u7.json").read_text())
    if original!=u7["training"] or sha("m24/u7.npz")!=u7["paired"]:
        raise ValueError("control")
    scripts = "ranking listwise selective directions overlap rules rule_scores compare screen universal blocks prepare forums"
    rec = dict(label="Exploratory development only. Paired pointwise 95% intervals.",checks=check(),
               scripts={n:sha(f"m24/{n}.py") for n in scripts.split()},numpy=np.__version__,
               u7=sha("m24/u7.json"),fastembed=sha(static.__file__),inputs={},weights={},scales={},
               seed=SEED,draws=DRAWS,temp=TEMP,classes=K,ridge=RIDGE,tasks={})
    rank,codes,rows,seen,trained = train(tree,rec)
    if rec["inputs"]!=original["inputs"]:
        raise ValueError("mismatched inputs")
    reversed_texts = ["Python calls Rust","Rust calls Python"]
    probe = [e.ids for e in tok.encode_batch_fast(reversed_texts)]
    diff = features(probe,codes)@rows
    rec["reversal_pair_l2"] = [float(np.linalg.norm(a)) for a in np.split(diff[0]-diff[1],2)]
    rng = np.random.default_rng(SEED)
    paired,means,boots = {},[],[]
    contrasts = [("u7","v1"),("rank","v1"),("u7_pair","v1"),("rank_pair","v1"),
                 ("rank","u7"),("u7_pair","u7"),("rank_pair","u7"),("rank_pair","rank"),("rank_pair","u7_pair")]
    for task in TASKS:
        d,texts,ids,gold,meta = load_task(task)
        bags = [e.ids for e in tok.encode_batch_fast(texts)]
        x,p = flatten(bags)
        unseen = lexical(bags)-seen
        covered = sum(int(codes[i])*(K+2)+int(codes[j]) in trained for i,j in unseen)
        z = np.stack(list(fe.query_embed(texts,batch_size=64)))
        queries = dict(v1=z)
        for j,(name,model) in enumerate([("u7",tree),("rank",rank)]):
            raw = z+predict(model,x,p)
            table = rows[:,j*1024:(j+1)*1024]
            queries[name] = norm(raw)
            queries[name+"_pair"] = norm(raw+features(bags,codes)@table)
            for i in (0,len(bags)-1):
                result = next(fe.query_embed(texts[i]))+predict(model,*flatten([bags[i]]))[0]
                result += table[keys(bags[i],codes)].sum(axis=0)
                np.testing.assert_allclose(norm(result),queries[name+"_pair"][i],atol=1.e-6)
        half = "source" if task in ("squad","esci") else "forums"
        ref = Path(f"m24/u1_{half}.json")
        orig = json.loads(ref.read_text())
        if (orig["paired_sha256"]!=sha(ref.with_suffix(".npz")) or orig["fastembed_static"]!=rec["fastembed"]
            or orig["tasks"][task]["inputs"]!=meta):
            raise ValueError("baseline inputs")
        scores = {}
        with np.load(ref.with_suffix(".npz")) as baseline,np.load("m24/u7.npz") as control:
            for k,v in [("qids",ids),("ideal_count",[min(10,len(g)) for g in gold])]:
                np.testing.assert_array_equal(v,baseline[task+"_"+k])
            for name,v in queries.items():
                hits,scores[name] = exact(v,d,gold)
                packed = np.packbits(hits,axis=1)
                if name=="v1":
                    np.testing.assert_array_equal(packed,baseline[task+"_v1"])
                elif name=="u7":
                    np.testing.assert_array_equal(packed,control[task+"_correction"])
                else:
                    paired[task+"_"+name] = packed
        change = np.column_stack([scores[a]-scores[b] for a,b in contrasts])
        means.append(change.mean(0))
        n,boot = bootstrap(task,ids,change,rng)
        boots.append(boot)
        rec["tasks"][task] = dict(ref=sha(ref),groups=n,unseen_types=len(unseen),covered_types=covered,
                                   ndcg={a:float(v.mean()) for a,v in scores.items()})
        print(task,rec["tasks"][task],flush=True)
    ci = np.percentile(np.mean(boots,axis=0),[2.5,97.5],axis=0)
    rec["changes"] = {a+" minus "+b:[v,*ci[:,i]]
                      for i,((a,b),v) in enumerate(zip(contrasts,np.mean(means,axis=0)))}
    with dest.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,**paired)
    rec["paired"] = sha(dest.with_suffix(".npz"))
    with dest.open("x") as f:
        json.dump(rec,f,indent=2,allow_nan=False)
    print(json.dumps(rec["changes"]))


if __name__=="__main__":
    main()
