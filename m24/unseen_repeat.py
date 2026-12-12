"""U30 sensitivity. Separate fits on disjoint word sets with independent inference."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from directions import norm
from local_zero import PATHS
from marginal import quantize
from probe_scores import evaluate
from rule_scores import models
from rules import predict,flatten
from screen import TextEmbedding,TASKS
from universal import sha,base
from unseen import OUT,UNION,solve,design,REG
from word_repeat import digest


def sum_rows(ids,w):
    c = Counter(ids)
    keys = sorted(c)
    return np.sqrt(np.array([c[k] for k in keys],"f"))@w[keys]


def data(w,q,tok):
    words = json.loads(PATHS["tokenizer"].read_text())["added_tokens"][5:]
    with np.load(PATHS["split"]) as f:
        ids,ptr = f["ids"],f["ptr"]
    if len(words)!=len(ptr)-1 or len(set(a["content"] for a in words))!=len(words):
        raise ValueError("word alignment")
    n = len(words)
    bucket = np.zeros(n,"i1")
    rows,cols,weights = [],[],[]
    y = np.empty((n,1024),"f")
    for start in range(0,n,4096):
        names = [v["content"] for v in words[start:start+4096]]
        for j,(word,e) in enumerate(zip(names,tok.encode_batch_fast(names),strict=True)):
            i = start+j
            bag = e.ids[1:-1]
            if ids[ptr[i]:ptr[i+1]].tolist()!=bag or words[i]["id"]!=len(w)+i:
                raise ValueError("expansion")
            bucket[i] = hashlib.sha256(word.encode()).digest()[0]%2
            a = sum_rows(bag,w)
            y[i] = (q[len(w)+i]-a)/np.linalg.norm(a+w[101]+w[102])
            for k,c in Counter(bag).items():
                rows.append(i)
                cols.append(k)
                weights.append(c/len(bag))
            rows.extend([i,i])
            cols.extend([len(w)+bag[0],len(w)+bag[-1]])
            weights.extend([.5,-.5])
    x = csr_matrix((np.asarray(weights,"f"),(rows,cols)),shape=(n,2*len(w)))
    diff = x-design(ptr,ids,len(w))["ends"]
    if diff.nnz and np.max(np.abs(diff.data))>1.e-6:
        raise ValueError("design")
    return x,y,bucket


def terms(ids,labels,known):
    groups = []
    for k in ids[1:-1]:
        if labels[k][:2]=="##" and groups:
            groups[-1].append(k)
        else:
            groups.append([k])
    out,covered = [],set()
    for g in groups:
        if len(g)==1 or max(g)>=30522:
            continue
        name = "".join(labels[k].removeprefix("##") for k in g)
        if name.isalpha() and name.isascii() and 4<=len(name)<=32:
            if name in known:
                covered.add(tuple(g))
            out.append(tuple(g))
    return Counter(out),covered


def load(rec):
    src = json.loads(Path("m24/u30.json").read_text())
    if (src["script"]!=sha("m24/unseen.py") or src["penalty"]!=REG or src["paired"]!=sha("m24/u30.npz")
        or src["models"]["ends"]["sha"]!=sha(OUT/"ends.npz")
        or digest(UNION)!=json.loads(Path("m24/u16.json").read_text())["bundles"]["union"]["files"]):
        raise ValueError("parent")
    rec.update(script=sha(__file__),u30=sha("m24/u30.json"),fits={},checks={})
    enc = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(UNION.resolve()),local_files_only=True)
    tok = Tokenizer.from_file(str(PATHS["tokenizer"]))
    tok.enable_truncation(max_length=512)
    tok.no_padding()
    _,trees,_,old = models()
    w = base()
    t = load_file(PATHS["weights"])
    union = t["embeddings"]*t["weights"][:,None]
    labels = [tok.id_to_token(i) for i in range(len(union))]
    known = set(labels[30522:])
    with np.load(OUT/"ends.npz") as f:
        betas = {"ends":f["q"]*f["s"][:,None]}
    x,y,bucket = data(w,union,old)
    print("independent features",x.shape,np.bincount(bucket),flush=True)
    rec["split"] = hashlib.sha256(bucket.tobytes()).hexdigest()
    for i,key in enumerate(("even","odd")):
        sub = x[bucket==i]
        support = np.unique(sub.indices)
        a = sub[:,support]
        b,stats = solve(a,a.T@y[bucket==i])
        v = np.zeros((x.shape[1],1024),"f")
        v[support] = b
        codes,s = quantize(v)
        path = OUT/(key+".npz")
        with path.open("xb") as f:
            np.savez(f,q=codes,s=s)
        betas[key] = codes*s[:,None]
        earlier = OUT/"repeat_precheck"/(key+".npz")
        if earlier.exists() and sha(earlier)!=sha(path):
            raise ValueError("fit changed")
        rec["fits"][key] = dict(n=sub.shape[0],support=len(support),solve=stats,sha=sha(path))
    def encode(task,texts,z):
        rows = [e.ids for e in tok.encode_batch_fast(texts)]
        v = np.stack(list(enc.query_embed(texts,batch_size=64)))
        c = predict(trees["correction"],*flatten([e.ids for e in old.encode_batch_fast(texts)]))
        changed = 0
        m = 0
        already = 0
        out = {k:v.copy() for k in betas}
        out["absent_only"] = v.copy()
        for i,row in enumerate(rows):
            groups,covered = terms(row,labels,known)
            already += len(covered)
            if not groups:
                continue
            changed+=1
            m+=len(groups)
            raw = sum_rows(row,union)
            np.testing.assert_allclose(norm(raw),v[i],atol=1.e-6)
            for k,b in [*betas.items(),("absent_only",betas["ends"])]:
                delta = np.zeros(1024,"d")
                for g,h in groups.items():
                    if k=="absent_only" and g in covered:
                        continue
                    scale = np.sqrt(h)*np.linalg.norm(sum_rows(g,w)+w[101]+w[102])
                    # Independent sum over distinct input pieces and explicit endpoint terms.
                    for token,count in Counter(g).items():
                        delta += (scale*count/len(g))*b[token]
                    delta += (scale/2)*b[g[0]+30522]
                    delta -= (scale/2)*b[g[-1]+30522]
                out[k][i] = norm(v[i]+delta/np.linalg.norm(raw))
        rec["checks"][task] = dict(affected=changed,words=m,total=len(texts))
        if rec["checks"][task]!=src["usage"][task]:
            raise ValueError("different set")
        rec["checks"][task]["covered_groups"] = already
        out["union_rules"] = v
        return {k:norm(a+c) for k,a in out.items()}
    return encode


if __name__=="__main__":
    evaluate("u30_repeat",load,[(a,b) for a in ("even","odd") for b in ("union_rules","ends","v1")]+
             [("ends","union_rules"),("ends","v1"),("absent_only","ends"),("absent_only","union_rules")])
    with np.load("m24/u30_repeat.npz") as new,np.load("m24/u30.npz") as ref:
        for task in TASKS:
            for k in ("ends","union_rules"):
                np.testing.assert_array_equal(new[task+"_"+k],ref[task+"_"+k])
