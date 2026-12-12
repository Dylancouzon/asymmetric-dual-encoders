"""Development only. Verify original v1, U42 and independent arithmetic on each task."""
from collections import Counter
import numpy as np
from public_encoder import PublicZero,normalized,matrix,N,OUT,sha,read
from probe_scores import evaluate


def explicit(model,ids):
    tokens = []
    for k in ids[1:-1]:
        if tokens and model.labels[k].startswith("##"):
            tokens[-1].append(k)
        else:
            tokens.append([k])
    row = [101]
    other = []
    for parts in tokens:
        index = model.keys.get(tuple(parts))
        if index is None:
            row.extend(parts)
            text = "".join(model.labels[k].removeprefix("##") for k in parts)
            if len(parts)>1 and text.isalpha() and text.isascii() and 4<=len(text)<=32:
                other.append(tuple(parts))
        else:
            row.append(index)
    def total(a):
        return sum(np.sqrt(c)*model.w[k].astype("d") for k,c in Counter(a).items())
    raw = total(row+[102])
    updated = raw.copy()
    for g,c in Counter(other).items():
        length = np.linalg.norm(total(g)+model.w[101]+model.w[102])
        v = sum(model.beta[k].astype("d")/len(g) for k in g)
        v += (model.beta[N+g[0]].astype("d")-model.beta[N+g[-1]])/2
        updated += np.sqrt(c)*length*v
    return normalized(raw),normalized(updated)


def load(rec):
    model = PublicZero()
    rec.update(script=sha(__file__),encoder=sha("m24/public_encoder.py"),model=model.meta,
               build=sha(OUT/"table.json"),coverage={})
    examples = ["","test test","æ!?","editorialization editorialization", " ".join(["oligopolistic"]*600)]
    for ids,y in zip(model.tok.encode_batch(examples),model.encode(examples),strict=True):
        np.testing.assert_allclose(y,explicit(model,ids.ids)[1],atol=1.e-6)
    def encode(task,texts,z):
        orig,x,delta = model.parts(texts)
        np.testing.assert_allclose(z,normalized(matrix(orig,N)@model.w[:N]),atol=1.e-6)
        raw = x@model.w
        a,b = normalized(raw),normalized(raw+delta)
        added = np.asarray(x[:,N:].getnnz(1)>0)
        fallback = (delta!=0).any(1)
        np.testing.assert_allclose(a[~added],z[~added],atol=1.e-6)
        np.testing.assert_array_equal(a[~fallback],b[~fallback])
        test = np.unique(np.r_[np.linspace(0,len(a)-1,64,dtype=int),np.flatnonzero(fallback)[:32]])
        for i in test:
            u,v = explicit(model,orig[i])
            np.testing.assert_allclose(a[i],u,atol=1.e-6)
            np.testing.assert_allclose(b[i],v,atol=1.e-6)
        rec["coverage"][task] = dict(added=int(added.sum()),fallback=int(fallback.sum()),n=len(a),checked=len(test))
        return dict(plain=a,public=b)
    return encode


if __name__=="__main__":
    evaluate("u42",load,[("plain","v1"),("public","v1"),("public","plain")])
