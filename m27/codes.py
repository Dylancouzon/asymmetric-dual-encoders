"""R8 with a conditional, piece-only approximation of short form corrections."""
from collections import Counter
import hashlib
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.sparse import csr_matrix,hstack
import dev
import morph_new
from forms import inputs, OUT, STELLA, PROMPT
from linear import bind, variant, frozen
from public_encoder import normalized, matrix
from public_words import sha, save, read, N

START = morph_new.START = time.monotonic()
NAME = "codes"


def family(word):
    if word.isdigit():
        return "number",word[:2]
    if word.isalpha():
        return "alpha",word[:2]
    return "mixed","".join(c for c in word if c.isalpha())


def held(word):
    key = "/".join(family(word))
    return int.from_bytes(hashlib.sha256(key.encode()).digest(),"big")%5 == 0


def eligible(s):
    return (s.isascii() and s.isalnum() and 2 <= len(s) <= 32
            and (len(s) <= 3 or not s.isalpha()) and s not in ("s3","k8s"))


def load(p):
    job,ptr,ids,cat = inputs()
    fit = read(OUT/"fit.json")
    worker = read(OUT/"receipt.json")
    if (fit["job"]!=job or fit["worker"]!=worker or worker["job"]!=sha(OUT/"job.json")
            or worker["teacher"]!=STELLA or worker["prefix"]!=PROMPT or worker["agreement"]<.999
            or fit["script"]!=sha("m24/forms_fit.py")):
        raise ValueError("U48")
    ix = np.flatnonzero(cat<=1)
    rows = [ids[ptr[k]:ptr[k+1]].tolist() for k in ix]
    words = p.tok.decode_batch(rows)
    keep = np.array([eligible(s) for s in words])
    if (~keep).sum()>2:
        raise ValueError("unexpected form")
    ranks = np.argsort(np.argsort(np.diff(ptr),kind="stable"))[ix[keep]]
    y = np.empty((len(ranks),1024),"f")
    for k in np.unique(ranks//8192):
        path = OUT/f"quad{k}.npy"
        if sha(path)!=worker["parts"][k]:
            raise ValueError("shard")
        mask = ranks//8192==k
        y[mask] = np.load(path)[ranks[mask]%8192]
    np.testing.assert_allclose(np.linalg.norm(y,axis=1),1,atol=1.e-5)
    return [r for r,m in zip(rows,keep) if m],np.array(words)[keep],y


def axes(t,rows):
    freq = np.bincount(np.concatenate(rows),minlength=N).astype("d")
    freq /= freq.sum()
    use = freq>0
    center = freq[use]@t[use].astype("d")
    a = t[use]-center
    scatter = a.T@(freq[use,None]*a)
    lam,v = np.linalg.eigh(scatter)
    result = ((t-center)@v[:,-4:])/np.sqrt(lam[-4:])
    np.testing.assert_allclose(freq@(result**2),1.,atol=1.e-6)
    return result.clip(-3,3).astype("f")


def design(rows,u):
    count = np.array(list(map(len,rows)))
    ptr = np.cumsum(np.r_[0,count])
    flat = np.concatenate(rows)
    mass = 1/np.repeat(count.astype("f"),count)
    def csr(values):
        return csr_matrix((values,flat,ptr),shape=(len(rows),N))
    pos = np.zeros(len(flat),"f")
    pos[ptr[:-1]] = .5
    pos[ptr[1:]-1] = -.5
    others = (np.repeat(csr(np.ones(len(flat),"f"))@u,count,axis=0)-u[flat])
    others /= np.repeat(count.astype("f")-1,count)[:,None]
    np.testing.assert_allclose(others[0],u[list(rows[0][1:])].mean(0),atol=2.e-6)
    x = hstack([csr(mass),csr(pos)]+[csr(.5*mass*z) for z in others.T],format="csr")
    x.sum_duplicates()
    x.eliminate_zeros()
    return x


def train(x,y):
    support = np.flatnonzero(np.bincount(x.indices,minlength=x.shape[1]) >= 4)
    if len(support)>2*N:
        raise ValueError("index")
    (a,b),meta = morph_new.fit(x[:,support],y)
    index = np.full(6*N,len(b)-1,"i4")
    index[support] = a[:len(support)]
    meta["index"] = hashlib.sha256(index).hexdigest()
    return (index,b),meta


def transfer(y,mean,predictions,kinds):
    out = {}
    for kind in sorted(set(kinds)):
        ix = np.flatnonzero(kinds==kind)
        truth = y[ix]
        z = mean[ix]
        base = .5*(truth-z)
        report = out[kind] = dict(n=len(ix))
        for key,delta in {"mean":np.zeros_like(z),**{k:v[ix] for k,v in predictions.items()}}.items():
            unit = normalized(z+2*delta)
            ranks = np.concatenate([(unit[i:i+256]@truth.T).argmax(1) for i in range(0,len(ix),256)])
            report[key] = dict(mse=float(np.square(delta-base).sum(1).mean(dtype="d")),
                               top1=int((ranks==np.arange(len(ix))).sum()))
    print("held",out)
    return out


def build(p):
    rows,words,y = load(p)
    va = np.array([held(w) for w in words])
    tr = ~va
    train_rows = [r for r,m in zip(rows,tr) if m]
    u = axes(p.t,train_rows)
    x = design(rows,u)
    meta = dict(script=sha(__file__),solver=sha("m27/morph_new.py"),job=sha(OUT/"job.json"),
                receipt=sha(OUT/"receipt.json"),train=len(train_rows),held=int(va.sum()),
                split=hashlib.sha256(va).hexdigest(),axis=hashlib.sha256(u).hexdigest(),
                fits={},panels=[],r8=sha("m27/linear.json"))
    test = x[va]
    truth = y[va]
    y = y[tr]
    x = x[tr]
    for i in range(0,len(train_rows),2048):
        y[i:i+2048] -= x[i:i+2048,:N]@p.t
    y *= .5
    for n in (96,4096):
        sub = x[:n]
        if n==96:
            # Use a sample with recurring pieces for the dense check.
            sub = x[::max(1,len(train_rows)//n)][:n]
        trial, _ = train(sub,y[:n,:32])
        if n==96:
            eligible_cols = np.flatnonzero(np.bincount(sub.indices,minlength=sub.shape[1])>=4)
            h = sub[:,eligible_cols].toarray().astype("d")
            g = h@h.T
            ref = g@np.linalg.solve(g+4*np.eye(n),y[:n,:32])
            np.testing.assert_allclose(morph_new.predict(trial,sub),ref,atol=1.e-5)
        print("pilot",n,time.monotonic()-START)
    models = {}
    predictions = {}
    for name,width in (("add",2*N),("cross",6*N)):
        models[name],info = train(x[:,:width],y)
        predictions[name] = morph_new.predict(models[name],test)
        meta["fits"][name] = info
        print(name,info["features"],time.monotonic()-START)
    del y,x
    meta["transfer"] = transfer(truth,test[:,:N]@p.t,predictions,
                                np.array([family(w)[0] for w in words[va]]))
    return models,u,meta,set(words[tr])


def run(root):
    p = dev.Pieces()
    models,u,meta,seen = build(p)
    delta = bind(root)
    model = variant(frozen(),disable_words=True)
    weights = model.arrays["table"][:N]*model.arrays["weight"][:N,None]
    spelling = morph_new.Spellings(p)
    def groups(row):
        i = 1
        while i<len(row)-1:
            j = i+1
            while j<len(row)-1 and spelling.cont[row[j]]:
                j += 1
            a = tuple(row[i:j])
            if len(a)>1 and eligible(spelling.word(a)):
                yield a
            i = j
    def encode(texts,z):
        rows = [model.encode(s,True) for s in texts]
        seq = [r[1] for r in rows]
        if any(max(k)>=N for k in seq):
            raise ValueError("dedicated row")
        parent = normalized(np.stack([r[-1] for r in rows])+np.stack([delta(model,k) for k in seq]))
        scale = np.linalg.norm(matrix(seq,N)@weights,axis=1)
        out = dict(parent=parent,add=parent.copy(),cross=parent.copy(),withheld=parent.copy(),exposed=parent.copy())
        starts,keys,freq = [],[],[]
        status = np.zeros(len(rows),int)
        direct = 0
        for i,row in enumerate(seq):
            bag = Counter(groups(row))
            if not bag:
                continue
            codes = [spelling.word(k) for k in bag]
            status[i] = 1 if all(held(w) for w in codes) else 2
            direct += any(w in seen for w in codes)
            for key,n in bag.items():
                starts.append(i)
                keys.append(key)
                freq.append(n)
        meta["panels"].append(dict(n=len(rows),held_only=int((status==1).sum()),
                                   any_nonheld_family=int((status==2).sum()),any_train_code=direct))
        for i in range(0,len(keys),1024):
            sl = slice(i,i+1024)
            local = keys[sl]
            x = design(local,u)
            mag = np.linalg.norm(matrix(local,N)@weights+weights[101]+weights[102],axis=1)
            mag *= np.sqrt(np.array(freq[sl],"f"))/scale[starts[sl]]
            for name,m in models.items():
                np.add.at(out[name],starts[sl],mag[:,None]*morph_new.predict(m,x))
        for k in models:
            out[k][status>0] = normalized(out[k][status>0])
        for k,b in (("withheld",1),("exposed",2)):
            out[k][status==b] = out["cross"][status==b]
        return out

    dev.evaluate(NAME,encode,meta,[("add","parent"),("cross","parent"),("cross","add"),
                                    ("withheld","parent"),("exposed","parent")],extra=True)
    r = read(Path("m27/linear.json"))
    own = read(Path("m27/codes.json"))
    if sha(dev.HOME/"linear.npz")!=r["private"] or sha(dev.HOME/"codes.npz")!=own["private"]:
        raise ValueError("paired")
    with np.load(dev.HOME/"linear.npz") as a,np.load(dev.HOME/"codes.npz") as b:
        for task in own["tasks"]:
            np.testing.assert_array_equal(a[task+"_fallback_plus"],b[task+"_parent"])
            if own["tasks"][task]["outputs"]["parent"]!=r["tasks"][task]["outputs"]["fallback_plus"]:
                raise ValueError("parent")
    print("R8 verified",time.monotonic()-START)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="codes",dir=dev.HOME) as root:
        run(Path(root))
