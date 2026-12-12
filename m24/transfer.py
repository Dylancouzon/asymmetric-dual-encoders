"""T1. Frozen transfer measurement. Store both rankings before summarizing scores."""
from pathlib import Path
import math
import sys
import time
import numpy as np

import transfer_data as data
from transfer_data import ROOT,TASKS,sha,read,save,digest
from transfer_docs import get,validate
from public_words import tokenizer,MODELS,BASE
from term_native import TermZero,OUT

LOCK = "0d8b1f7acf732d6c79c30c0db51fde720dae232654ee9959c75e564427ee7703"
TRAIN = "32cbdc27d9932b8de5bf016f8a4002916339feebee5a4a42d57edac444255d9b"
DEV = "af25539d0bcda277704f6827bd5a5fc80ad19a711d8940cd3c720b22db19d063"
SCRIPTS = "transfer.py transfer_data.py transfer_docs.py transfer_pins.json TRANSFER.md public_words.py prepare.py forums.py"
FILE = Path("m24/t1")
SEED,DRAWS = 20261212,10000
MODELS_USED = ("v1","terms2")


def encoders():
    from fastembed import TextEmbedding
    import fastembed.text.static_embedding as static
    if sha("m24/u57.json")!=LOCK:
        raise ValueError("lock")
    ref = read(Path("m24/u57.json"))
    if (ref["fastembed"]!=sha(static.__file__) or ref["v1"]!=MODELS or read(OUT/"build.json")!=ref["build"]
        or any(sha("m24/"+k)!=h for k,h in ref["build"]["scripts"].items())):
        raise ValueError("model")
    tok = tokenizer()
    tok.no_truncation()
    fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(BASE),local_files_only=True)
    native = TermZero("terms2")
    def embed(texts):
        v1 = np.stack(list(fe.query_embed(texts,batch_size=64)))
        u = np.stack([native.encode(s) for s in texts])
        validate(v1,len(texts))
        validate(u,len(texts))
        counts = []
        for s,y in zip(texts,u,strict=True):
            inspect,seg,*_ = native.encode(s,inspect=True)
            np.testing.assert_array_equal(inspect,y)
            counts.append(len(set(seg[1:-1])))
        return (v1,u),np.array(counts)
    return tok,embed


def bags(tok):
    from forums import forum
    from prepare import dataset
    dev = set()
    for task,fn in [("squad",dataset),("esci",dataset),("programmers",forum),("physics",forum)]:
        dev.update(tuple(sorted(e.ids)) for e in tok.encode_batch_fast(fn(task)[1]))
    if digest(sorted(dev))!=DEV:
        raise ValueError("development inventory")
    p = Path("work/m24/natural/questions.npz")
    if sha(p)!=TRAIN:
        raise ValueError("training inventory")
    with np.load(p) as f:
        x,b = f["ids"],f["ptr"]
    train = {tuple(sorted(x[i:j].tolist())) for i,j in zip(b,b[1:])}
    if len(train)!=131072:
        raise ValueError("training bags")
    return train,dev


def ranks(q,d):
    """Check every top ten with two exhaustive float64 scans and different selection methods."""
    d = d.astype("d")
    top = []
    for i in range(0,len(q),64):
        sub = q[i:i+64].astype("d")
        y = sub@d.T
        check = np.einsum("ij,kj->ik",sub,d,optimize=False)
        if not np.max(np.abs(y-check))<1.e-11:
            raise ValueError("dot product")
        for v,w,x in zip(y,check,sub,strict=True):
            border = min(np.partition(v,-10)[-10],np.partition(w,-10)[-10])-1.e-10
            active = np.where((v>=border)|(w>=border))[0]
            # Sum all competitive products in a fixed order, including duplicate documents.
            for k in active:
                v[k] = w[k] = math.fsum(d[k]*x)
            a = np.argsort(-v,kind="stable")[:10]
            b = sorted(active.tolist(),key=lambda k:(-w[k],k))[:10]
            np.testing.assert_array_equal(a,b)
            top.append(a)
    return np.asarray(top,"i4")


def group_ids(task,ids):
    if task=="guten":
        return np.arange(len(ids)),"topic"
    parts = [k.rpartition("_") for k in ids]
    names = [a for a,_,_ in parts]
    if all(a and b and c for a,b,c in parts) and 1<len(set(names))<len(ids):
        return np.unique(names,return_inverse=True)[1],"prefix"
    return np.arange(len(ids)),"unclustered"


def values(top,gold):
    labels = np.array([[g.get(int(k),0) for k in row] for g,row in zip(gold,top,strict=True)],"u1")
    ideal = np.array([(sorted(g.values(),reverse=True)+[0]*10)[:10] for g in gold],"u1")
    return labels,ideal


def ndcg(labels,ideal):
    w = 1/np.log2(np.arange(2,12))
    if (labels.shape!=ideal.shape or ideal.shape[1]!=10 or ideal.min()<0 or ideal.max()>2 or labels.min()<0
        or np.any(ideal[:,0]<1) or np.any(ideal[:,1:]>ideal[:,:-1])
        or np.any(np.sort(labels,axis=1)[:,::-1]>ideal)):
        raise ValueError("gains")
    return (labels@w)/(ideal@w)


def independent(top,gold):
    def dcg(seq):
        return math.fsum(v/math.log2(i+2) for i,v in enumerate(seq))
    return np.array([dcg([g.get(int(k),0) for k in r])/dcg(sorted(g.values(),reverse=True)[:10])
                     for r,g in zip(top,gold,strict=True)])


def run():
    start = time.monotonic()
    out = FILE.with_suffix(".npz")
    if out.exists() or FILE.with_suffix(".json").exists():
        raise FileExistsError(out)
    meta = dict(lock=LOCK,train=TRAIN,dev=DEV,sources=data.sources(),scripts={k:sha("m24/"+k) for k in SCRIPTS.split()},
                seed=SEED,draws=DRAWS,numpy=np.__version__,tasks={})
    tok,encode = encoders()
    train,dev = bags(tok)
    arrays = {}
    for task in TASKS:
        docs,ids,q,gold,level,info = data.parse(task)
        d,receipt = get(task,docs)
        vectors,terms = encode(q)
        ids_raw = [e.ids for e in tok.encode_batch_fast(q)]
        bag = [tuple(sorted(r)) for r in ids_raw]
        overlap = np.asarray([[k in train,k in dev] for k in bag])
        groups,unit = group_ids(task,ids)
        info.update(unit=unit,worker=receipt,unknown=sum(100 in r for r in ids_raw),
                    truncated=sum(len(r)>512 for r in ids_raw),fallback=int(((terms==0)|(terms>32)).sum()),
                    vectors={})
        res = dict(group=groups,level=level,overlap=overlap,terms=terms)
        for k,v in zip(MODELS_USED,vectors,strict=True):
            top = ranks(v,d)
            score,ideal = values(top,gold)
            np.testing.assert_allclose(ndcg(score,ideal),independent(top,gold),rtol=0,atol=1.e-12)
            info["vectors"][k] = digest(v.tolist())
            res[k],res[k+"_top"],res["ideal"] = score,top,ideal
        meta["tasks"][task] = info
        arrays.update({task+"_"+k:v for k,v in res.items()})
        print(task,"checked",len(ids),time.monotonic()-start,flush=True)
    with out.open("xb") as f:
        np.savez_compressed(f,**arrays)
    meta.update(paired=sha(out),seconds=time.monotonic()-start)
    meta["results"] = report(out,meta)
    save(FILE.with_suffix(".json"),meta)
    verify()


def delta_stats(x):
    d = x[:,1]-x[:,0]
    return dict(n=len(d),v1=float(x[:,0].mean()),terms2=float(x[:,1].mean()),delta=float(d.mean()),
                wins=int((d>1.e-12).sum()),losses=int((d< -1.e-12).sum()))


def sample(x,g,rng):
    size = np.bincount(g)
    totals = np.bincount(g,weights=x)
    if size.min()<1:
        raise ValueError("clusters")
    draws = []
    for _ in range(DRAWS//100):
        ids = rng.integers(len(size),size=(100,len(size)))
        draws.append(totals[ids].sum(1)/size[ids].sum(1))
    return np.concatenate(draws)


def report(path,meta):
    ci = lambda a:np.percentile(a,[2.5,97.5]).tolist()
    rng = np.random.default_rng(SEED)
    summary = {}
    draws = []
    with np.load(path) as f:
        for task in TASKS:
            a = {k.removeprefix(task+"_"):f[k] for k in f.files if k.startswith(task+"_")}
            ideal = a["ideal"]
            for k in MODELS_USED:
                top = a[k+"_top"]
                if (top.shape!=ideal.shape or top.min()<0 or top.max()>=meta["tasks"][task]["stats"]["documents"]
                    or (np.diff(np.sort(top,axis=1))==0).any()):
                    raise ValueError("rank ids")
            x = np.column_stack([ndcg(a[k],ideal) for k in MODELS_USED])
            g = a["group"]
            draws.append(sample(x[:,1]-x[:,0],g,rng))
            o = a["overlap"]
            clean = ~o.any(1)
            summary[task] = dict(**delta_stats(x),groups=len(set(g)),interval=ci(draws[-1]),
                    train_dev_overlap=o.sum(0).tolist(),disjoint=delta_stats(x[clean]) if clean.any() else None)
            if task=="guten":
                summary[task]["levels"] = {str(i):delta_stats(x[a["level"]==i]) for i in range(1,5)
                                            if np.any(a["level"]==i)}
    out = {k:float(np.mean([s[k] for s in summary.values()])) for k in ("v1","terms2","delta")}
    if all(s["disjoint"] for s in summary.values()):
        out["disjoint_delta"] = float(np.mean([s["disjoint"]["delta"] for s in summary.values()]))
    out.update(interval=ci(np.mean(draws,axis=0)),tasks=summary)
    return out


def verify():
    meta = read(FILE.with_suffix(".json"))
    p = FILE.with_suffix(".npz")
    if (meta["lock"]!=LOCK or meta["train"]!=TRAIN or meta["dev"]!=DEV or meta["seed"]!=SEED or meta["draws"]!=DRAWS
        or meta["paired"]!=sha(p) or tuple(meta["tasks"])!=TASKS or report(p,meta)!=meta["results"]):
        raise ValueError("replay")
    print("T1 verified",meta["results"])


if __name__=="__main__":
    {"run":run,"verify":verify}[sys.argv[1]]()
