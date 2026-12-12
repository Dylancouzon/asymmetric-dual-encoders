"""U40. Check original and extended vocabularies independently of native hashing."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

from dict_inputs import split
from directions import norm
from packed_rows import Packed,ROOT,sha,N,NAMES,read
from probe_scores import evaluate
from rules import flatten,predict
from screen import TASKS
from title_repeat import Titles,FIRST


def load(rec):
    title = Titles()
    f = title.model
    w = load_file(FIRST/"diagonal/model.safetensors")
    base = w["embeddings"][:N]*w["weights"][:N,None]
    names = json.loads((ROOT/"titles/terms.json").read_text())
    if sha(ROOT/"titles/terms.json")!=read(Path("m24/u37.json"))["job"]["terms"]:
        raise ValueError("title labels")
    lex = {k:i for i,k in enumerate(f.labels[N:title.n],N)}
    extra = {k[0]:i for i,k in enumerate(names,title.n)}
    if len(lex)!=title.n-N or len(extra)!=len(names) or lex.keys()&extra.keys():
        raise ValueError("vocabulary")
    cont = [k.startswith("##") for k in f.labels[:N]]
    packed = {k:Packed(k) for k in NAMES}
    rec.update(script=sha(__file__),build=packed["titles"].info,
               helper=sha("m24/title_repeat.py"),group=sha("m24/dict_inputs.py"),checks={})

    def expected(groups,use_titles):
        ids = [101]
        missing = Counter()
        for g in groups:
            word = "".join(f.labels[j].removeprefix("##") for j in g)
            if len(g)>1 and word.isalpha() and word.isascii() and 4<=len(word)<=32:
                dest = lex.get(word)
                if dest is None and use_titles:
                    dest = extra.get(word)
                if dest is not None:
                    ids.append(dest)
                    continue
                missing[g]+=1
            ids.extend(g)
        ids.append(102)
        return ids,missing

    def numerical(ids,missing,c):
        total = np.zeros(1024,"d")
        for j,n in Counter(ids).items():
            if j<N:
                v = base[j]
            else:
                row = title.extra[j-title.n] if j>=title.n else w["embeddings"][j]*w["weights"][j]
                a = row.reshape(16,64)
                step = np.maximum(np.max(np.abs(a),axis=1,keepdims=True),1.e-9)/7
                v = (step*np.rint(a/step)).ravel()
            total += np.sqrt(n)*v.astype("d")
        for g,n in missing.items():
            group = sum(np.sqrt(k)*base[j].astype("d") for j,k in Counter(g).items())
            mag = np.sqrt(n)*np.linalg.norm(group+base[101]+base[102])
            adjustment = f.beta[list(g)].mean(0)+.5*(f.beta[N+g[0]]-f.beta[N+g[-1]])
            total += mag*adjustment.astype("d")
        return norm(norm(total)+c)

    def encode(task,texts,z):
        out = {}
        orig = [e.ids for e in f.orig.encode_batch_fast(texts)]
        c = predict(f.rules,*flatten(orig))
        if task!="synthetic":
            out["diagonal"],out["diagonal_title"] = title.batch(texts)(FIRST/"diagonal")
        v = {k:np.empty_like(c) for k in NAMES}
        checks = hits = 0
        diff = 0.
        for i,text in enumerate(texts):
            groups = split(orig[i],cont)
            matched = False
            for k in NAMES:
                y,ids = packed[k].encode(text,inspect=True)
                test,missing = expected(groups,k=="titles")
                if ids!=test:
                    raise ValueError("grouping")
                if k=="titles" and max(ids)>=title.n:
                    matched = True
                    hits+=1
                ref = numerical(test,missing,c[i])
                diff = max(diff,float(np.max(np.abs(y-ref))))
                if diff>2.e-6:
                    raise ValueError(("coordinate",diff))
                v[k][i] = y
                checks+=1
            if not matched:
                np.testing.assert_array_equal(v["titles"][i],v["diagonal"][i])
        rec["checks"][task] = dict(rows=len(texts),checked=checks,matched=hits,max_abs=diff)
        print(task,rec["checks"][task],flush=True)
        out.update(packed=v["diagonal"],extended=v["titles"])
        return out

    cases = ["","  ","[UNK] [SEP] [CLS]","no added words","猫","😀","naïve","a"*512,"x "*600]
    for k in np.linspace(0,len(names)-1,32,dtype=int):
        word = names[k][0]
        cases.extend([word.upper(),word+" "+word,"_"+word+"_"," ".join([word]*512),"qzzqxqzzx qzzqxqzzx "+word])
    encode("synthetic",cases,None)
    return encode


if __name__=="__main__":
    evaluate("u40",load,[("packed","v1"),("packed","diagonal"),("extended","v1"),
                         ("extended","packed"),("extended","diagonal_title")])
    with np.load("m24/u37.npz") as ref,np.load("m24/u40.npz") as actual:
        for task in TASKS:
            for k in ("diagonal","diagonal_title"):
                np.testing.assert_array_equal(ref[task+"_"+k],actual[task+"_"+k])
