"""Disjoint refits and opposite-family retrieval diagnostic."""
import hashlib
from collections import Counter
from pathlib import Path
import tempfile
import time
import numpy as np
import codes as c
import dev
from public_encoder import matrix,normalized
from public_words import N,read,sha

NAME = "codes_repeat"


def side(s):
    h = int.from_bytes(hashlib.sha256("/".join(c.family(s)).encode()).digest(),"big")%5
    return (h+1)//2


def fit(p,meta):
    rows,words,y = c.load(p)
    bucket = np.array([side(w) for w in words])
    ref = read(Path("m27/codes.json"))["meta"]
    if ref["script"]!=sha("m27/codes.py") or hashlib.sha256(bucket==0).hexdigest()!=ref["split"]:
        raise ValueError("split")
    estimates = {}
    for n in (1,2):
        where = np.flatnonzero(bucket==n)
        r = [rows[i] for i in where]
        u = c.axes(p.t,r)
        x = c.design(r,u)
        out = .5*(y[where]-x[:,:N]@p.t)
        info = meta["fits"][str(n)] = dict(axis=hashlib.sha256(u).hexdigest(),n=len(r))
        models = {}
        for name,width in (("add",2*N),("cross",6*N)):
            models[name],info[name] = c.train(x[:,:width],out)
        estimates[n] = u,models
        print(n,len(r),time.monotonic()-c.START)
    return estimates


def run(root):
    p = dev.Pieces()
    meta = dict(script=sha(__file__),source=sha("m27/codes.py"),first=sha("m27/codes.json"),fits={})
    estimates = fit(p,meta)
    model = c.variant(c.frozen(),disable_words=True)
    delta = c.bind(root)
    w = model.arrays["table"][:N]*model.arrays["weight"][:N,None]
    s = c.morph_new.Spellings(p)
    def groups(row):
        i = 1
        while i<len(row)-1:
            j = i+1
            while j<len(row)-1 and s.cont[row[j]]:
                j += 1
            a = tuple(row[i:j])
            if len(a)>1 and c.eligible(s.word(a)):
                yield a
            i = j

    def encode(texts,z):
        rows = [model.encode(q,True) for q in texts]
        seq = [r[1] for r in rows]
        if any(max(k)>=N for k in seq):
            raise ValueError("word")
        base = normalized(np.stack([r[-1] for r in rows])+np.stack([delta(model,k) for k in seq]))
        mag = np.linalg.norm(matrix(seq,N)@w,axis=1)
        out = {k:base.copy() for k in ("add1","add2","cross1","cross2","outside","inside","outside_add")}
        keys,starts,freq = [],[],[]
        for i,row in enumerate(seq):
            for k,n in Counter(groups(row)).items():
                keys.append(k)
                starts.append(i)
                freq.append(n)
        for i in range(0,len(keys),1024):
            sl = slice(i,i+1024)
            ids = np.array(starts[sl])
            local = keys[sl]
            side_id = np.array([side(s.word(k)) for k in local])
            outside = np.where(side_id==1,2,1)
            inside = np.where(side_id==2,2,1)
            if np.any(side_id==outside):
                raise ValueError("family exposure")
            norm = np.linalg.norm(matrix(local,N)@w+w[101]+w[102],axis=1)
            norm *= np.sqrt(np.array(freq[sl],"f"))/mag[ids]
            for n,(u,models) in estimates.items():
                x = c.design(local,u)
                for k,m in models.items():
                    adj = norm[:,None]*c.morph_new.predict(m,x)
                    np.add.at(out[k+str(n)],ids,adj)
                    mask = outside==n
                    name = "outside" if k=="cross" else "outside_add"
                    np.add.at(out[name],ids[mask],adj[mask])
                    if k=="cross":
                        mask = inside==n
                        np.add.at(out["inside"],ids[mask],adj[mask])
        if starts:
            touched = np.unique(starts)
            for a in out.values():
                a[touched] = normalized(a[touched])
        out["parent"] = base
        return out
    checks = [("cross1","add1"),("cross2","add2"),("outside","inside"),("outside","outside_add")]
    checks += [(k,"parent") for k in ("cross1","cross2","outside","inside","outside_add")]
    dev.evaluate(NAME,encode,meta,checks,extra=True)
    first = read(Path("m27/linear.json"))
    own = read(Path("m27/codes_repeat.json"))
    if sha(dev.HOME/"linear.npz")!=first["private"] or sha(dev.HOME/"codes_repeat.npz")!=own["private"]:
        raise ValueError("paired")
    with np.load(dev.HOME/"linear.npz") as a,np.load(dev.HOME/"codes_repeat.npz") as b:
        for task in own["tasks"]:
            np.testing.assert_array_equal(a[task+"_fallback_plus"],b[task+"_parent"])
            if own["tasks"][task]["outputs"]["parent"]!=first["tasks"][task]["outputs"]["fallback_plus"]:
                raise ValueError("parent")
    print("R8 verified",time.monotonic()-c.START)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="codes_repeat",dir=dev.HOME) as root:
        run(Path(root))
