"""U58. Test the remaining direct correction after out-of-fold term prediction."""
import sys
import time
import numpy as np
from natural_fit import load,representations,normalized,fit,flatten,predict,interpret,OUT
from natural_scores import checks
from term_scores import Features,models,run,evaluate,TASKS
from term_features import OUT as TERMS,STEP,read,sha,save
from term_native import TermZero

DEST = OUT.parent/"cross_terms"
KEYS = ("even","odd","full")


def train():
    start = time.monotonic()
    rows,y,meta = load()
    source = Features()
    checks(source.f)
    rec = {}
    trees = models(rec)
    if any(meta[k]!=rec["training"][k] for k in meta):
        raise ValueError("upstream")
    for i in range(0,len(rows),STEP):
        path = TERMS/f"term{i}.npz"
        if sha(path)!=rec["training"]["shards"][i//STEP]["sha"]:
            raise ValueError("shard")
        with np.load(path) as f:
            x,half = f["x"],f["half"]
        c = np.zeros((len(x),2),"f")
        for h,k in enumerate(("odd","even")):
            sub = x[half==h]
            c[half==h] = np.column_stack([run(sub,*a) for a in trees[k]])
        p,lex = representations(source.f,rows[i:i+STEP])
        offset = 0
        for j,r in enumerate(lex):
            a,b = source.source.basis(r)
            sl = slice(offset,offset+len(a))
            if np.any(half[sl]!=(i+j)%2):
                raise ValueError("split")
            if j%512==0:
                u,v,w = source.one(r,p[j])
                np.testing.assert_array_equal(u,x[sl])
                for m,n in ((a,v),(b,w)):
                    np.testing.assert_allclose(m,n,atol=1.e-6)
            y[i+j] -= normalized(p[j]+c[sl,0]@a+c[sl,1]@b)
            offset += len(a)
        if offset!=len(x):
            raise ValueError("offset")
        if i<2*STEP or (i+STEP)%16384==0:
            print("questions",i+STEP,time.monotonic()-start)
    meta = dict(script=sha(__file__),terms=sha(TERMS/"model.json"),natural=sha(OUT/"fit.json"),
                inference=sha("m24/term_scores.py"),files={})
    DEST.mkdir(exist_ok=True)
    for k,s in zip(("smoke","smoke",*KEYS),[slice(512),slice(4096),slice(None,None,2),slice(1,None,2),slice(None)]):
        sub = rows[s]
        model = fit(y[s],*flatten(sub))
        sample = [sub[0],sub[len(sub)//2],sub[-1]]
        for a,r in zip(predict(model,*flatten(sample)),sample,strict=True):
            np.testing.assert_allclose(a,interpret(model,r),atol=1.e-6)
        print(k,len(sub),time.monotonic()-start)
        if time.monotonic()-start>900:
            raise RuntimeError("training cap")
        if k!="smoke":
            path = DEST/(k+".npy")
            with path.open("xb") as f:
                np.save(f,model)
            meta["files"][k] = sha(path)
    save(DEST/"fit.json",dict(meta,seconds=time.monotonic()-start))


def prepare(rec):
    meta = read(DEST/"fit.json")
    native = TermZero("terms2")
    direct = OUT/"full.npy"
    if (meta["script"]!=sha(__file__) or meta["terms"]!=sha(TERMS/"model.json")
        or meta["natural"]!=sha(OUT/"fit.json") or meta["inference"]!=sha("m24/term_scores.py")
        or read(OUT/"fit.json")["files"]["full"]["sha"]!=sha(direct)
        or native.info!=read(DEST.parents[2]/"m24/u57.json")["build"]):
        raise ValueError("dependencies")
    rec.update(fit=meta,baseline=sha("m24/u57.json"),direct=sha(direct))
    rules = {"direct":np.load(direct)}
    for k in KEYS:
        path = DEST/(k+".npy")
        if sha(path)!=meta["files"][k]:
            raise ValueError("rules")
        rules[k] = np.load(path)
    def encode(task,texts,z):
        p = np.stack([native.encode(s) for s in texts])
        args = flatten([e.ids for e in native.tok.encode_batch_fast(texts)])
        return dict(terms2=p,**{k:normalized(p+predict(m,*args)) for k,m in rules.items()})
    return encode


if __name__=="__main__":
    if sys.argv[1:]==["train"]:
        train()
    elif sys.argv[1:]==["score"]:
        start = time.monotonic()
        evaluate("u58",prepare,[(k,b) for k in (*KEYS,"direct") for b in ("terms2","v1")]+[("full","direct")])
        with np.load("m24/u57.npz") as a,np.load("m24/u58.npz") as b:
            for task in TASKS:
                np.testing.assert_array_equal(a[task+"_terms2"],b[task+"_terms2"])
        print("parent replayed",time.monotonic()-start)
    else:
        raise SystemExit("train or score")
