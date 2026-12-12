"""Does overlapping lexical evidence survive an unfamiliar greedy split?"""
import hashlib
import time

import numpy as np
from scipy.sparse import csr_matrix, diags

import dev
from public_encoder import matrix, normalized
from public_words import inventory, M, N, OUT, MODELS, sha, read


def held(word):
    return int.from_bytes(hashlib.sha256(word[:4].encode()).digest(), "big") % 5 == 0


class Spellings:
    def __init__(self, pieces):
        labels = [pieces.tok.id_to_token(k) for k in range(N)]
        self.cont = [s.startswith("##") for s in labels]
        self.label = [s.removeprefix("##") for s in labels]
        self.stems = {s: k for k, s in enumerate(labels)
                      if len(s) >= 3 and s.isascii() and s.isalpha()}
        self.limit = max(map(len, self.stems))

    def word(self, ids):
        return "".join(self.label[k] for k in ids)

    def groups(self, ids):
        i = 1
        while i < len(ids)-1:
            j = i+1
            while j < len(ids)-1 and self.cont[ids[j]]:
                j += 1
            if j > i+1:
                key = tuple(ids[i:j])
                s = self.word(key)
                if 4 <= len(s) <= 32 and s.isascii() and s.isalpha():
                    yield key
            i = j

    def design(self, rows):
        cols, values, ptr = [], [], [0]
        for keys in rows:
            word = self.word(keys)
            cols.extend(keys)
            values.extend([1/len(keys)]*len(keys))
            stems = [(N+k, length**2) for length in range(3, min(len(word), self.limit+1))
                     for i in range(len(word)-length+1)
                     if (k := self.stems.get(word[i:i+length])) is not None]
            total = sum(w for _, w in stems)
            for k, w in stems:
                cols.append(k)
                values.append(w/total)
            ptr.append(len(cols))
        x = csr_matrix((np.array(values, 'f'), cols, ptr), shape=(len(rows), 2*N))
        x.sum_duplicates()
        return x


def fit(x, y, block=128):
    """Solve each output block together, with one shared step size per block."""
    used = np.unique(x.indices)
    x = x[:,used]
    xt = x.T.tocsr()
    g = (xt@x).tocsr()
    g.setdiag(g.diagonal()+4)
    g.sort_indices()
    pre = 1/np.sqrt(g.diagonal())
    a = (diags(pre)@g@diags(pre)).tocsr()
    a.sort_indices()
    beta = np.zeros((x.shape[1], y.shape[1]), 'f')
    errors = []
    for j in range(0, y.shape[1], block):
        part = slice(j,j+block)
        b = xt@np.ascontiguousarray(y[:,part])
        r = pre[:,None]*b
        p = r.copy()
        z = np.zeros_like(p)
        norm = initial = np.vdot(r,r)
        for _ in range(24):
            v = a@p
            alpha = norm/np.vdot(p,v)
            z += alpha*p
            r -= alpha*v
            next_norm = np.vdot(r,r)
            if next_norm < 1.e-9*initial:
                break
            p *= next_norm/norm
            p += r
            norm = next_norm
        w = pre[:,None]*z
        err = float(np.linalg.norm(g@w-b)/np.linalg.norm(b))
        if not err < .01:
            raise ValueError(("solver",err))
        errors.append(err)
        beta[:,part] = w
        if j == 0:
            print("fit", x.shape, a.nnz, err, time.monotonic()-START)
    remap = np.full(2*N, len(used), dtype="i4")
    remap[used] = np.arange(len(used))
    beta = np.vstack((beta,np.zeros((1,beta.shape[1]),'f')))
    info = dict(errors=errors, features=len(used), weights=hashlib.sha256(beta).hexdigest(),
                index=hashlib.sha256(remap).hexdigest())
    return (remap,beta), info


def predict(model, x):
    remap,beta = model
    h = csr_matrix((x.data, remap[x.indices], x.indptr), shape=(x.shape[0],len(beta)))
    return h@beta


def target(p, x, selected):
    # The Pieces loader verified this exact file against the U42 table.
    t = np.load(OUT/"isolated.npy",mmap_mode="r")
    if t.shape != (N+M,1024):
        raise ValueError("target")
    y = np.empty((len(selected),1024),'f')
    for i in range(0,len(selected),2048):
        sl = slice(i,i+2048)
        y[sl] = .5*(t[N+selected[sl]]-x[sl,:N]@p.t)
    return y


def experiment():
    p = dev.Pieces()
    s = Spellings(p)
    _,_,ptr,ids = inventory()
    train, test = [], []
    for i,(a,b) in enumerate(zip(ptr,ptr[1:])):
        (test if held(s.word(ids[a:b])) else train).append(i)
    tr, va = np.array(train[:131072]), np.array(test[:16384])
    if (len(tr),len(va)) != (131072,16384):
        raise ValueError("inventory")
    def rows(idx):
        return [ids[ptr[k]:ptr[k+1]].tolist() for k in idx]
    for n in (48,2048):
        x = s.design(rows(tr[:n]))
        y = target(p,x,tr[:n])[:,:32]
        trial, _ = fit(x,y)
        if n == 48:
            g = (x@x.T).toarray().astype("d")
            ref = g@np.linalg.solve(g+4*np.eye(n),y)
            np.testing.assert_allclose(predict(trial,x),ref,atol=1.e-5)
        print("pilot",n,time.monotonic()-START)
    x, v = s.design(rows(tr)), s.design(rows(va))
    np.testing.assert_allclose(x[:,:N].sum(1).A1,1,atol=1.e-6)
    mass = v[:,N:].sum(1).A1
    np.testing.assert_allclose(mass[mass>0],1,atol=1.e-6)
    y, truth = target(p,x,tr), target(p,v,va)
    print("design",x.shape,x.nnz,time.monotonic()-START)
    def mse(a):
        return float(np.square(a).sum(axis=1).mean(dtype="d"))
    meta = dict(script=sha(__file__), v1=MODELS, inventory=sha(OUT/"input.json"),
                isolated=read(OUT/"table.json")["probe"]["out"], train=len(tr), test=len(va),
                split=hashlib.sha256(np.r_[tr,va]).hexdigest(), overlap_test=int((mass>0).sum()),
                zero_mse=mse(truth), arms={}, coverage=[])
    models = {}
    for name, width in (("pieces",N),("overlap",2*N)):
        models[name],info = fit(x[:,:width],y)
        info["test_mse"] = mse(truth-predict(models[name],v))
        meta["arms"][name] = info
        print(name, info["test_mse"],time.monotonic()-START)
    del x,v,y,truth
    seen = {s.word(k) for k in rows(tr)}
    meta["fit_seconds"] = time.monotonic()-START

    def encode(texts, z):
        seq = [e.ids for e in p.tok.encode_batch_fast(texts)]
        target_rows, groups, scales = [],[],[]
        coverage = np.zeros(4, dtype=int)
        from collections import Counter
        for i, row in enumerate(seq):
            bag = Counter(s.groups(row))
            words = [s.word(k) for k in bag]
            coverage += [bool(bag),any(w in seen for w in words),
                         any(held(w) for w in words),bool(bag) and all(held(w) for w in words)]
            for k,c in bag.items():
                groups.append(k)
                scales.append(np.sqrt(c))
                target_rows.append(i)
        meta["coverage"].append(dict(n=len(texts), changed=int(coverage[0]),
                                     any_seen=int(coverage[1]),any_held=int(coverage[2]),
                                     only_held=int(coverage[3])))
        out = {name:z.copy() for name in models}
        if not groups:
            return out
        raw = matrix(seq,N)@p.w
        np.testing.assert_allclose(normalized(raw),z,atol=1.e-5)
        touched = np.unique(target_rows)
        for start in range(0,len(groups),2048):
            sl = slice(start,start+2048)
            local = groups[sl]
            x = s.design(local)
            mag = np.linalg.norm(matrix(local,N)@p.w+p.w[101]+p.w[102],axis=1)
            weight = mag*np.array(scales[sl],"f")
            for name,model in models.items():
                if start == 0:
                    out[name][touched] = raw[touched]
                np.add.at(out[name],target_rows[sl],weight[:,None]*predict(model,x))
        for a in out.values():
            a[touched] = normalized(a[touched])
        return out
    dev.evaluate("morph_new",encode,meta,[("overlap","pieces")],extra=True)


if __name__ == "__main__":
    START = time.monotonic()
    experiment()
