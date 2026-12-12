"""Train shared role coefficients on independent shuffled contexts. Local exploration."""
from collections import Counter
import hashlib
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

import numpy as np
from safetensors.numpy import load_file
from scipy.sparse import hstack, csr_matrix
import dev
import morph_new
from morph_new import Spellings, fit as compact_fit, predict
from public_words import inventory, M, N, OUT, tokenizer, read, sha, save
from public_encoder import matrix, normalized

QUAD = Path("work/m24/quad")
NAME = "morph_quad"
START = time.monotonic()
morph_new.START = START


def progress(*args):
    print(*args, round(time.monotonic()-START,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def fit(x,y):
    # The original helper allocates a two-role index. Compact active columns first.
    used = np.unique(x.indices)
    if len(used) > 2*N:
        raise ValueError("compact width")
    (small,coef),info = compact_fit(x[:,used],y)
    index = np.full(3*N,len(coef)-1,"i4")
    index[used] = small[:len(used)]
    info["index"] = hashlib.sha256(index).hexdigest()
    return (index,coef),info


def design(s, rows):
    x = s.design(rows)
    n = len(rows)
    ids = np.array([[k[0],k[-1]] for k in rows],"i4")
    edge = csr_matrix((np.tile(np.array([.5,-.5],"f"),n),ids.ravel(),
                       np.arange(0,2*n+1,2)),shape=(n,N))
    return hstack((x,edge),format="csr")


def reliability(a,b):
    xy = np.einsum("ij,ij->i",a,b)
    total = np.einsum("ij,ij->i",a,a)+np.einsum("ij,ij->i",b,b)+2*xy
    return (4*xy/np.maximum(total,1.e-15)).clip(0,1)


def sources():
    r = read(Path("m24/u43.json"))["models"]
    if (r!=read(QUAD/"models.json") or r["job"]["table"]!=sha(OUT/"table.json")
            or r["files"]["weighted"]["sha"]!=sha(QUAD/"weighted.safetensors")
            or read(OUT/"table.json")["input"]!=read(OUT/"input.json")):
        raise ValueError("U43")
    for h in range(2):
        if (r["worker"]["out"][h]!=sha(QUAD/f"quad_out{h}.npy")
                or r["job"]["raw"][h]!=sha(QUAD/f"raw{h}.npy")):
            raise ValueError("shuffled estimates")
    return r


def train(s):
    r = sources()
    idx,counts,ptr,ids = inventory()
    if len(idx)!=r["job"]["n"] or counts.mean()!=r["mean"]:
        raise ValueError("order")
    scale = 1/(1+(counts[-M:]/counts.mean()).astype("f"))
    correction = r["reliability"]["added"]["two"]
    finite = (len(idx)-1)/(len(idx)-4)
    base = load_file(QUAD/"weighted.safetensors")
    w = base["embeddings"][:N]*base["weights"][:N,None]
    m = dict(script=sha(__file__), inputs=sha("m24/u43.json"), helper=sha("m27/morph_new.py"),
             base=hashlib.sha256(w).hexdigest(), source=sha(QUAD/"models.json"), words=M,
             pooled=correction, finite=finite, fits={})
    def rows(lo,hi):
        return [ids[a:b].tolist() for a,b in zip(ptr[lo:hi],ptr[lo+1:hi+1])]

    def targets(lo,hi,key):
        sl = slice(N+lo,N+hi)
        raw = matrix(rows(lo,hi),N)@w
        norm = np.linalg.norm(raw+w[101]+w[102],axis=1,keepdims=True)
        def part(h):
            i = slice(len(idx)-M+lo,len(idx)-M+hi)
            out = np.load(QUAD/f"quad_out{h}.npy",mmap_mode="r")
            ref = np.load(QUAD/f"raw{h}.npy",mmap_mode="r")
            return (out[i]-ref[i])*scale[lo:hi,None]
        if key in (0,1):
            return part(key)/norm
        y = base["embeddings"][sl]*base["weights"][sl,None]-raw
        change = (.5*correction)*(part(0)+part(1))
        anchor = (y-change)/norm
        if lo == 0:
            np.testing.assert_allclose(anchor*norm+change,y,atol=2.e-6)
        return anchor

    np.testing.assert_allclose(reliability(np.array([[1.],[1.],[2.],[0.]]),
                                           np.array([[1.],[-1.],[1.],[0.]])),[1,0,8/9,0])
    for size in (64,4096):
        x = design(s,rows(0,size))
        y = targets(0,size,"isolated")[:,:32]
        trial, _ = fit(x,y)
        if size==64:
            g = (x@x.T).toarray().astype("d")
            ref = g@np.linalg.solve(g+4*np.eye(size),y)
            np.testing.assert_allclose(predict(trial,x),ref,atol=1.e-5)
        progress("pilot",size)

    x = design(s,rows(0,M))
    progress("design",x.shape,x.nnz)
    y = np.empty((M,1024),"f")
    arrays = []
    for key in ("isolated",0,1):
        for i in range(0,M,4096):
            j = min(M,i+4096)
            y[i:j] = targets(i,j,key)
        if not np.isfinite(y).all():
            raise ValueError("target")
        progress("target",key)
        (index,coef),info = fit(x,y)
        m["fits"][str(key)] = info
        if arrays:
            np.testing.assert_array_equal(index,prev)
        prev = index
        arrays.append(coef)
        progress("trained",key,max(info["errors"]))
    del y,base,x
    anchor, a, b = arrays
    f = reliability(a,b)*finite
    m["role_quantiles"] = {}
    for i,name in enumerate(("mean","substring","edge")):
        role = index[N*i:N*(i+1)]
        valid = role[role<len(f)-1]
        m["role_quantiles"][name] = np.quantile(f[valid],[.1,.5,.9]).tolist()
    m["fit_seconds"] = time.monotonic()-START
    estimates = .5*(a+b)
    models = dict(isolated=(index,anchor),pooled=(index,anchor+estimates*correction),
                  joint=(index,anchor+estimates*f[:,None]))
    m["models"] = {k:hashlib.sha256(t).hexdigest() for k,(_,t) in models.items()}
    return w,models,m


def experiment():
    tok = tokenizer()
    s = Spellings(SimpleNamespace(tok=tok))
    w,models,meta = train(s)
    unit = normalized(w)
    progress("models",meta["role_quantiles"])

    def encode(texts,z):
        rows = [e.ids for e in tok.encode_batch_fast(texts)]
        raw = matrix(rows,N)@w
        shift = np.zeros_like(raw)
        keys,starts,freq = [],[],[]
        for i,row in enumerate(rows):
            for k,n in Counter(s.groups(row)).items():
                keys.append(k)
                starts.append(i)
                freq.append(n)
            k,c = np.unique(row[1:-1],return_counts=True)
            if not 1 <= len(k) <= 32:
                continue
            adj = w[k]*np.sqrt(c.astype("f"))[:,None]
            eig,v = np.linalg.eigh((unit[k]@unit[k].T).astype("d"))
            coeff = (v@((v.sum(0)*3)/(eig+2))).astype("f").clip(0)
            norm = np.linalg.norm(w[101]+w[102]+adj.sum(0))
            shift[i] = ((coeff-1)@adj)/norm
        out = {k:raw.copy() for k in models}
        for i in range(0,len(keys),2048):
            sl = slice(i,i+2048)
            local = keys[sl]
            x = design(s,local)
            mag = np.linalg.norm(matrix(local,N)@w+w[101]+w[102],axis=1)
            mag *= np.sqrt(np.array(freq[sl],"f"))
            for name, model in models.items():
                np.add.at(out[name],starts[sl],mag[:,None]*predict(model,x))
        out["alone"] = normalized(out["joint"])
        for key in models:
            out[key] = normalized(normalized(out[key])+shift)
        return out

    dev.evaluate(NAME,encode,meta,[("joint","isolated"),("joint","pooled"),("joint","alone")],extra=True)
    progress("evaluated")


def compare():
    rng = np.random.default_rng(dev.SEED)
    files = ("competition",NAME)
    refs = [read(Path("m27",k+".json")) for k in files]
    paths = [dev.HOME/(k+".npz") for k in files]
    if any(r["private"]!=sha(p) for r,p in zip(refs,paths)):
        raise ValueError("paired")
    estimates,boots = [],[]
    contrasts = [("joint","R7_joint"),("alone","R7_fallback")]
    report = dict(script=sha(__file__),receipts=[sha(Path("m27",k+".json")) for k in files],tasks={})
    with np.load(paths[0]) as old,np.load(paths[1]) as new:
        for task,_,_,ids,_,_,_ in dev.tasks(True):
            p = task+"_"
            for k in ("v1","ideal"):
                np.testing.assert_array_equal(new[p+k],old[p+k])
            if refs[0]["tasks"][task]["outputs"]["v1"]!=refs[1]["tasks"][task]["outputs"]["v1"]:
                raise ValueError("identity")
            def score(data,key):
                hit = np.unpackbits(data[p+key],axis=1)[:,:10]
                d = 1/np.log2(np.arange(2,12))
                val = hit@d/d.cumsum()[data[p+"ideal"]-1]
                ref = refs[int(data is new)]["tasks"][task]["ndcg"][key]
                np.testing.assert_allclose(val.mean(),ref,atol=1.e-12,rtol=0.)
                return val
            delta = np.column_stack([score(new,a)-score(old,b[3:]) for a,b in contrasts])
            _, draws = dev.bootstrap(task,ids,delta,rng)
            estimates.append(delta.mean(0))
            boots.append(draws)
            report["tasks"][task] = dev.summary([estimates[-1]],[draws],contrasts)
    report.update(four=dev.summary(estimates[:4],boots[:4],contrasts),
                  long=dev.summary(estimates[4:],boots[4:],contrasts))
    save(Path("m27",NAME+"_compare.json"),report)
    progress(report["four"])


if __name__=="__main__":
    if sys.argv[1:]!=["compare"]:
        experiment()
    compare()
