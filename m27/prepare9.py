"""Prepare training-only inputs for the R9 isolated worker."""
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, save_npz

from characters import WIDTH, design
from natural_fit import load
from public_encoder import weights, matrix
from public_words import BASE,N,tokenizer,save,sha
from dev import HOME,normalized


def sorted_windows(texts):
    # Independent within-window sorting preserves the same boundary sentinels.
    lengths = np.array([len(s[:2048].lower().split()) for s in texts])
    arrays = [np.r_[np.uint32(256),np.frombuffer(" ".join(s[:2048].lower().split()).encode(),
                   dtype="u1"),np.uint32(257)] for s in texts]
    raw = np.concatenate(arrays).astype("u4")
    row = np.repeat(np.arange(len(lengths),dtype="i4"),list(map(len,arrays)))
    rr,cc,dd = [],[],[]
    for n in range(2,6):
        ok = row[n-1:] == row[:len(row)-n+1]
        x = np.sort(np.lib.stride_tricks.sliding_window_view(raw,n)[ok],axis=1)
        h = x[:,0]+1
        for j in range(1,n):
            h = h*np.uint32(16777619) ^ (x[:,j]+1)
        code = (h ^ (h>>16))*np.uint32(2654435761)
        rr.append(row[n-1:][ok])
        cc.append(code%WIDTH)
        dd.append(np.where(code>>31,-1,1).astype("f"))
    out = csr_matrix((np.concatenate(dd),(np.concatenate(rr),np.concatenate(cc))),shape=(len(texts),WIDTH))
    out.data /= np.repeat(np.sqrt(out.multiply(out).sum(1).A1),np.diff(out.indptr))
    return out


def main():
    out = HOME/"r9"
    out.mkdir(exist_ok=False)
    rows,t,_ = load()
    q = tokenizer().decode_batch(rows,skip_special_tokens=True)
    t -= normalized(matrix(rows,N)@weights(BASE/"model.safetensors"))
    np.save(out/"target.npy",t)
    a,x = design(q)
    save_npz(out/"byte.npz",a)
    save_npz(out/"windows.npz",x)
    print("ordered",x.shape,x.nnz)
    y = sorted_windows(q)
    save_npz(out/"sorted.npz",y)
    print("sorted",y.shape,y.nnz)
    save(out/"job.json",dict(code=sha(__file__),design=sha("m27/characters.py"),
                            source=sha("work/m24/natural/probe.json"),
                            assets={k:sha(out/k) for k in ("windows.npz","sorted.npz","byte.npz","target.npy")}))


if __name__=="__main__":
    main()
