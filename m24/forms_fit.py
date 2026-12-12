"""U48. Compile only the new whole-word rows, independently of evaluation."""
from collections import Counter
import time
import numpy as np
from safetensors.numpy import save_file
from forms import inputs,OUT,TABLE,STELLA,PROMPT,sha,read,save
from public_words import BASE,N,tokenizer
from public_encoder import weights
from public_table import design,quant


def train():
    start = time.monotonic()
    tokenizer()
    job,ptr,ids,cat = inputs()
    worker = read(OUT/"receipt.json")
    if (worker["job"]!=sha(OUT/"job.json") or worker["teacher"]!=STELLA or worker["prefix"]!=PROMPT
        or worker["agreement"]<.999 or len(worker["parts"])!=(len(cat)+8191)//8192
        or read(TABLE/"table.json")["probe"]["out"]!=sha(TABLE/"isolated.npy")):
        raise ValueError("probe")
    w = weights(BASE/"model.safetensors")
    t = np.load(TABLE/"isolated.npy",mmap_mode="r")[:N]
    order = np.argsort(np.diff(ptr),kind="stable")
    counts,designs = design(ptr,ids,N)
    means = designs[:,:N]
    codes = np.empty((len(cat),1024),"i1")
    scales = np.empty(len(cat),"f")
    for j,h in enumerate(worker["parts"]):
        i = j*8192
        k = order[i:i+8192]
        path = OUT/f"quad{j}.npy"
        if sha(path)!=h:
            raise ValueError("shard")
        y = np.load(path)
        a = counts[k]@w
        length = np.linalg.norm(a+w[101]+w[102],axis=1,keepdims=True)
        rows = a+.5*length*(y-means[k]@t)
        codes[k],scales[k] = quant(rows)
        for u in (0,len(k)-1):
            row = k[u]
            original = ids[ptr[row]:ptr[row+1]]
            ref = sum(np.sqrt(n)*w[r] for r,n in Counter(original).items())
            check = ref+.5*np.linalg.norm(ref+w[101]+w[102])*(y[u]-t[original].mean(0))
            np.testing.assert_allclose(rows[u],check,atol=4.e-6)
        if j<2 or j%8==7:
            print("compiled",i+len(k),time.monotonic()-start,flush=True)
    p = OUT/"extra.safetensors"
    if p.exists():
        raise FileExistsError(p)
    save_file(dict(embeddings=codes,weights=scales),str(p))
    save(OUT/"fit.json",dict(script=sha(__file__),job=job,worker=worker,model=sha(p),bytes=p.stat().st_size,
         encoder=sha("m24/public_encoder.py"),compile=sha("m24/public_table.py"),seconds=time.monotonic()-start))


if __name__=="__main__":
    train()
