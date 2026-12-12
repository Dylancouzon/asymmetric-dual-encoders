"""V1 self-reconstruction through counterfactual WordPiece splits."""
from collections import Counter
import hashlib
import time
import numpy as np
from scipy.linalg import eigh, cholesky, solve_triangular

from dev import evaluate, Pieces, normalized, sha

RANK = 64


def split(word, vocab, alternate):
    # Hide the entire word, then use either longest or next-longest admissible prefix.
    starts = [i for i in range(len(word)-1,0,-1) if word[:i] in vocab]
    if not starts:
        raise ValueError("missing letter")
    i = starts[min(int(alternate),len(starts)-1)]
    ids = [vocab[word[:i]]]
    while i < len(word):
        j = next(j for j in range(len(word),i,-1) if "##"+word[i:j] in vocab)
        ids.append(vocab["##"+word[i:j]])
        i = j
    return ids


def sum_rows(w, ids):
    k,c = np.unique(ids,return_counts=True)
    return np.sqrt(c.astype("f"))@w[k]


def fit(x,y):
    # Solve in whitened coordinates, then retain the leading left singular vectors.
    gram = (x.T@x).astype("d")
    gram.flat[::len(gram)+1] += np.trace(gram)/len(gram)
    cov = (x.T@(y-x)).astype("d")
    l = cholesky(gram,lower=True)
    t = solve_triangular(l,cov,lower=True)
    _,u = eigh(t@t.T,subset_by_index=(len(t)-RANK,len(t)-1))
    a = solve_triangular(l.T,u,lower=False)
    b = u.T@t
    np.testing.assert_allclose(a.T@gram@a,np.eye(RANK),atol=1e-6)
    np.testing.assert_allclose(a.T@cov,b,atol=1e-6)
    return a.astype("f"),b.astype("f")


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def eligible(word):
    return 4 <= len(word) <= 20 and word.isascii() and word.isalpha()


def main():
    start = time.monotonic()
    model = Pieces()
    del model.t
    w = model.w
    vocab = model.tok.get_vocab()
    labels = [model.tok.id_to_token(i) for i in range(len(w))]
    keys = np.array([k for k,s in enumerate(labels) if eligible(s)])
    y = w[keys]
    test = keys%5 == 0
    meta = dict(script=sha(__file__), rows=digest(w), rank=RANK,
                examples=len(keys), held=int(test.sum()), coverage=[], mse={}, maps={})
    data = {}
    for name in ("greedy","short"):
        seq = [split(labels[k],vocab,name=="short") for k in keys]
        assert all(len(r)>1 and labels[k]=="".join(labels[t].removeprefix("##") for t in r)
                   for k,r in zip(keys,seq))
        data[name] = np.stack([sum_rows(w,r) for r in seq])
    meta["different"] = int(np.any(data["greedy"]!=data["short"],1).sum())
    maps = {}
    for name,x in data.items():
        a,b = fit(x[~test],y[~test])
        for other,u in data.items():
            error = u[test]-y[test]
            shift = .5*(u[test]@a)@b
            meta["mse"][name+" on "+other] = [float(np.mean(v**2)) for v in (error,error+shift)]
        maps[name] = fit(x,y)
        meta["maps"][name] = [digest(v) for v in maps[name]]
    meta["bytes_per_map"] = sum(v.nbytes for v in maps["greedy"])
    meta["fit_seconds"] = time.monotonic()-start
    print("fit",meta["fit_seconds"],meta["mse"])
    def encode(texts,z):
        out = {s:z.copy() for s in ("greedy","parallel","short","resplit")}
        n = alt = 0
        for j,e in enumerate(model.tok.encode_batch_fast(texts)):
            seq = e.ids
            groups = []
            i = 1
            while i < len(seq)-1:
                end = i+1
                while end < len(seq)-1 and labels[seq[end]].startswith("##"):
                    end += 1
                if end>i+1:
                    g = seq[i:end]
                    s = "".join(labels[t].removeprefix("##") for t in g)
                    if eligible(s) and s not in vocab and not labels[g[0]].startswith("##"):
                        assert g == split(s,vocab,False)
                        groups.append((i,end,split(s,vocab,True)))
                i = end
            if not groups:
                continue
            n += 1
            raw = sum_rows(w,seq)
            np.testing.assert_allclose(normalized(raw),z[j],atol=2e-6)
            c = Counter(seq)
            changes = {name:np.zeros_like(raw) for name in ("greedy","parallel","short")}
            new = seq.copy()
            for i,end,replacement in reversed(groups):
                new[i:end] = replacement
                ids = seq[i:end]
                x = np.array([c[t]**-.5 for t in ids],"f")@w[ids]
                for name,(a,b) in maps.items():
                    delta = .5*((x@a)@b)
                    changes[name] += delta
                    if name=="greedy":
                        changes["parallel"] += x*((delta@x)/max(x@x,1e-12))
            for name,change in changes.items():
                out[name][j] = normalized(z[j]+change/np.linalg.norm(raw))
            if new != seq:
                alt += 1
                out["resplit"][j] = normalized(sum_rows(w,new))
        meta["coverage"].append(dict(total=len(texts),eligible=n,alternative=alt))
        return out
    evaluate("order_self",encode,meta,[("greedy","parallel"),("greedy","short")],extra=True)


if __name__ == "__main__":
    main()
