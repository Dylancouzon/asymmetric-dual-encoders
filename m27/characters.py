"""R6. A finite difference-free byte-window sketch with no lexical tokenizer at inference."""
import hashlib
import time
import numpy as np
from scipy.sparse import csr_matrix
from dev import evaluate, normalized, sha
from natural_fit import load
from public_encoder import matrix, weights
from public_words import N, BASE, tokenizer

WIDTH = 32768


def design(texts):
    # Use distinct boundary bytes via uint32 sentinels.
    arrays = [np.frombuffer(" ".join(s[:2048].lower().split()).encode(), dtype="u1") for s in texts]
    lengths = np.array(list(map(len,arrays)))
    ptr = np.cumsum(np.r_[0,lengths+2])
    seq = np.empty(ptr[-1], "u4")
    seq[ptr[:-1]] = 256
    seq[ptr[1:]-1] = 257
    row = np.repeat(np.arange(len(arrays),dtype="i4"),lengths+2)
    pos = np.arange(len(row))
    inside = (pos>ptr[row]) & (pos<ptr[row+1]-1)
    seq[inside] = np.concatenate(arrays)
    def make(r,c,v,n):
        x = csr_matrix((v,(r,c)),shape=(len(arrays),n),dtype="f")
        x.sum_duplicates()
        scale = np.sqrt(x.multiply(x).sum(1).A1)
        if np.any(scale == 0):
            raise ValueError("empty sketch")
        x.data /= np.repeat(scale,np.diff(x.indptr))
        return x
    plain = make(row,seq,np.ones(len(seq),"f"),258)
    h = seq+1
    rr,cc,sign = [],[],[]
    for j in range(1,5):
        h = h[:-1]*np.uint32(16777619) ^ (seq[j:]+1)
        ok = row[:-j] == row[j:]
        code = (h[ok] ^ (h[ok] >> 16))*np.uint32(2654435761)
        rr.append(row[j:][ok])
        cc.append(code % WIDTH)
        sign.append(np.where(code>>31,-1,1).astype("f"))
    return plain, make(np.concatenate(rr),np.concatenate(cc),np.concatenate(sign),WIDTH)


def solve(x,y):
    # Shared step per block, equivalent to CG on a block diagonal system.
    a = x.T.tocsr()
    scale = 1/np.sqrt(x.multiply(x).sum(0).A1+2)
    b = scale[:,None]*(a@y)
    def op(p):
        z = scale[:,None]*p
        return scale[:,None]*(a@(x@z)+2*z)
    z = np.zeros_like(b)
    r,p = b.copy(),b.copy()
    mag = power = np.vdot(r,r)
    for i in range(16):
        v = op(p)
        step = power/np.vdot(p,v)
        z += step*p
        r -= step*v
        new = np.vdot(r,r)
        if new < mag*1.e-10:
            break
        p *= new/power
        p += r
        power = new
    err = float(np.linalg.norm(b-op(z))/np.sqrt(mag))
    if not np.isfinite(err) or err >= 1:
        raise ValueError(("solver",err))
    return z*scale[:,None], err


def experiment():
    start = time.monotonic()
    a,b = design(["xy","yx","xy",""])
    np.testing.assert_array_equal(a[0].toarray(),a[1].toarray())
    assert (b[0]!=b[1]).nnz and not (b[0]!=b[2]).nnz
    sample = np.eye(4,dtype="f")
    v,e = solve(a,sample)
    np.testing.assert_allclose(v,np.linalg.solve((a.T@a).toarray()+2*np.eye(258),a.T@sample),atol=1.e-5)
    rows, target, _ = load()
    texts = tokenizer().decode_batch(rows,skip_special_tokens=True)
    w = weights(BASE/"model.safetensors")
    meta = dict(script=sha(__file__), source=sha("work/m24/natural/job.json"),
                targets=sha("work/m24/natural/probe.json"), width=WIDTH, errors={})
    for n in (128,1024,len(rows)):
        x0,x = design(texts[:n])
        if n < len(rows):
            print("pilot",n,solve(x,target[:n,:32])[1],time.monotonic()-start)
    models = {}
    for k,features in (("bytes",x0),("windows",x),("residual",x)):
        if k == "residual":
            target -= normalized(matrix(rows,N)@w)
        models[k],meta["errors"][k] = solve(features,target)
        print("trained",k,meta["errors"][k],time.monotonic()-start)
    meta["models"] = {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in models.items()}
    def encode(texts,z):
        x0,x = design(texts)
        return dict(byte=normalized(x0@models["bytes"]), windows=normalized(x@models["windows"]),
                    residual=normalized(z+x@models["residual"]))
    evaluate("characters",encode,meta,[("windows","byte")],extra=True)


if __name__ == "__main__":
    experiment()
