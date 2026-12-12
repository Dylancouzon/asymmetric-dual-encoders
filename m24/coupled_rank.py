"""D29. Check a training proxy against the adaptive U56 tasks. No artifact export."""
import sys
import time
from pathlib import Path
import numpy as np
import coupled as c
from public_eval import evaluate,normalized,TASKS,verify
from term_scores import models,Features,representations,run,sha,read

FITS = (*c.HALVES,"full")
CONTRASTS = [(k+"_"+a,k+"_"+b) for k in FITS for a,b in
             (("coupled","unchanged"),("independent","unchanged"),("coupled","independent"))]
CONTRASTS += [("full_"+a,"v1") for a in c.ARMS]


def fold(trees,change,x,truth):
    result = []
    for h,(nodes,bias) in enumerate(trees):
        updated = nodes.copy()
        idx = updated["key"]<0
        updated["value"][idx] += change.reshape(2,64,61)[h][idx]
        result.append((updated,bias))
        np.testing.assert_allclose(run(x,*result[-1]),truth[h::2],rtol=0,atol=1.e-12)
    return result


def prepare(rec):
    c.start = time.monotonic()
    c.verify()
    previous = read(c.FILE)
    if not all(r["passes"] for r in previous["results"].values()):
        raise ValueError("D28")
    original = {}
    trees = models(original)
    u = read(Path("m24/u56.json"))
    if any(u[k]!=v for k,v in original.items()) or u["paired"]!=sha("m24/u56.npz"):
        raise ValueError("U56")
    x,y,half = c.data()
    _,g = c.geometry(x,y,half,original)
    rec.update(script=sha(__file__),d28=sha(c.FILE),solves={},
               diagnostic="Uncompressed research reference. No replacement of locked U57.")
    outputs = {}
    for h,k in enumerate(FITS):
        fit = half==h if h<2 else np.ones(len(x),bool)
        cells = np.repeat(fit,2)
        train = g[cells][:,cells] if h<2 else g
        ids,pred = c.leaves(x[fit],trees[k])
        freq = np.bincount(ids.ravel(),minlength=2*64*61)
        scale = 1/np.sqrt(np.maximum(1,freq))
        a = c.design(ids,scale)
        err = pred-y[fit].ravel()
        rec["solves"][k] = {}
        outputs[k+"_unchanged"] = trees[k]
        print("fit",k,len(pred),time.monotonic()-c.start,flush=True)
        for key in c.ARMS[1:]:
            b,info = c.solve(a,train,err,key=="coupled")
            if info["flag"]!=0 or (h<2 and info["digest"]!=previous["solves"][k][key]["digest"]):
                raise ValueError((k,key,info))
            outputs[k+"_"+key] = fold(trees[k],scale*b,x[fit][:4096],(pred+a@b)[:8192])
            rec["solves"][k][key] = info
            print(k,key,info,time.monotonic()-c.start,flush=True)
        del ids,a,train
    return outputs


def load(rec):
    predictors = prepare(rec)
    f = Features()
    def encode(task,texts,z):
        if time.monotonic()-c.start>720:
            raise TimeoutError()
        raw = [e.ids for e in f.f.model.tok.encode_batch_fast(texts)]
        p,rows = representations(f.f,raw)
        out = {k:np.empty_like(p) for k in predictors}
        for start in range(0,len(rows),2048):
            obs = [f.one(r,v) for r,v in zip(rows[start:start+2048],p[start:start+2048],strict=True)]
            ptr = np.cumsum([0]+[len(a) for a,_,_ in obs])
            x = np.vstack([a for a,_,_ in obs])
            for k,trees in predictors.items():
                left,right = [run(x,*a).astype("f") for a in trees]
                for j,(_,a,b) in enumerate(obs):
                    i = j+start
                    sl = slice(ptr[j],ptr[j+1])
                    out[k][i] = normalized(p[i]+left[sl]@a+right[sl]@b)
        return out
    return encode


def check():
    r = read(Path("m24/d29.json"))
    if r["script"]!=sha(__file__) or r["d28"]!=sha(c.FILE):
        raise ValueError("source")
    verify("d29")
    with np.load("m24/d29.npz") as a,np.load("m24/u56.npz") as ref:
        for task in TASKS:
            for k in FITS:
                np.testing.assert_array_equal(a[task+"_"+k+"_unchanged"],ref[task+"_"+k])
    print("matched 12 controls")
    change = r["changes"]
    d,lo,_ = change["full_coupled minus full_unchanged"]
    margin = min(t["ndcg"]["full_coupled"]-t["ndcg"]["full_unchanged"] for t in r["tasks"].values())
    print("worst change",margin,"gate",d>=.002 and lo>0 and margin>=-.001 and
          all(change[k+"_coupled minus "+k+"_unchanged"][0]>0 for k in c.HALVES)
          and change["full_coupled minus full_independent"][0]>0)


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        evaluate("d29",load,CONTRASTS)
    check()
