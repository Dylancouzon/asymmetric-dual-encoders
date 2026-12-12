"""U53. Independent numerical check of lookup and packed computation against U50."""
from collections import Counter
from pathlib import Path
import numpy as np
from legacy_native import LegacyZero,N,NAMES,HERE,sha,read
from legacy_transfer import load as parent,weights,Titles,SIGNAL,FORMS,inputs
from probe_scores import evaluate,TASKS
from directions import norm
from dict_inputs import split
from rules import flatten,predict


def load(rec):
    reference = parent({})
    t = Titles()
    f = t.model
    base = weights(SIGNAL/"signal_both/model.safetensors")
    w = weights(FORMS/"extra.safetensors")
    _,ptr,piece,cat = inputs()
    known = {tuple(x.ids[1:-1]):k for k,x in enumerate(f.orig.encode_batch_fast(f.labels[N:t.n]),N)}
    if len(known)!=t.n-N or known.keys()&t.lookup.keys():
        raise ValueError("ambiguous keys")
    keys = {**known,**t.lookup}
    start = t.n+len(t.extra)
    index = []
    for k,(a,b) in enumerate(zip(ptr,ptr[1:])):
        g = tuple(piece[a:b].tolist())
        if cat[k]<3 and g not in keys:
            keys[g] = start+len(index)
            index.append(k)
    f.labels.extend(["word"]*len(index))
    cont = [s.startswith("##") for s in f.labels[:t.n]]
    native = {name:LegacyZero(name) for name in NAMES}
    rec.update(script=sha(__file__),build=native["legacy8"].info,checks={},
               deps={k:sha(HERE/(k+".py")) for k in ("title_repeat","legacy_transfer","dict_inputs","word_check","unseen_repeat")})
    if len(keys)!=rec["build"]["n"]:
        raise ValueError("number of keys")

    def expand(row):
        ids = [101]
        for g in split(row,cont):
            if g in keys:
                ids.append(keys[g])
            else:
                ids.extend(g)
        return ids+[102]

    def expected(ids,c):
        full = np.zeros(1024,"d")
        packed = np.zeros_like(full)
        for j,n in Counter(ids).items():
            row = base[j] if j<t.n else t.extra[j-t.n] if j<start else w[index[j-start]]
            full += np.sqrt(n)*row.astype("d")
            if j>=N:
                a = row.reshape(-1,64)
                s = np.maximum(1.e-9,np.abs(a).max(axis=1,keepdims=True))/7
                row = (np.rint(a/s)*s).ravel()
            packed += np.sqrt(n)*row.astype("d")
        d = f.adjustment(ids)
        return [norm(norm(v+d)+c) for v in (packed,full)]

    def encode(task,texts,z):
        r = [e.ids for e in f.orig.encode_batch_fast(texts)]
        old = [expand(e.ids) for e in f.tok.encode_batch_fast(texts)]
        c = predict(f.rules,*flatten(r))
        out = {k:np.empty_like(c) for k in NAMES}
        diff = {k:0. for k in NAMES}
        count = 0
        for i,text in enumerate(texts):
            ids = expand(r[i])
            count += int(ids!=old[i])
            for k,ref in zip(NAMES,expected(ids,c[i]),strict=True):
                y,actual = native[k].encode(text,inspect=True)
                error = float(np.max(np.abs(y-ref)))
                if actual!=ids or not error<2.e-6:
                    raise ValueError(("native mismatch",task,k,i,error))
                diff[k] = max(diff[k],error)
                out[k][i] = y
        rec["checks"][task] = dict(rows=len(r),max_abs=diff,segmentation=count)
        if task!="synthetic":
            y = out["extended"] = reference(task,texts,z)["extended"]
            rec["checks"][task]["max_vs_u50"] = float(np.max(np.abs(y-out["legacy8"])))
        print(task,rec["checks"][task],flush=True)
        return out

    tests = ["","x","[CLS]","[UNK] [SEP]","猫","café","🐦","x "*600,"1a xx 2026 2026"]
    for i in np.linspace(0,len(index)-1,32,dtype=int):
        k = index[i]
        word = f.orig.decode(piece[ptr[k]:ptr[k+1]].tolist())
        tests.extend([word,word.upper(),"_"+word+"_"," ".join([word]*512),"zqzztk "+word+" zqzztk"])
    encode("synthetic",tests,None)
    return encode


if __name__=="__main__":
    evaluate("u53",load,[(k,p) for k in NAMES for p in ("v1","extended")]+[("legacy4","legacy8")])
    with np.load("m24/u50.npz") as a,np.load("m24/u53.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(a[task+"_extended"],b[task+"_extended"])
