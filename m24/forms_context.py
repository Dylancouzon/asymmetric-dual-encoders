"""U51. Unbiased centered response of the new lexical block, scaled by repeatability."""
from pathlib import Path
import time
import numpy as np
from safetensors.numpy import save_file,load_file
from forms_groups import OUT,TABLE,PREVIOUS,NEW,N,SEEDS,PASSES,read,sha,save,scripts,versions
from forms import OUT as FORMS,inputs
from public_table import quant
from public_words import STELLA,PROMPT

ARMS = ("early","late","joint")


def train():
    start = time.monotonic()
    job = read(OUT/"quad_job.json")
    worker = read(OUT/"quad_receipt.json")
    extra = read(OUT/"forms_receipt.json")
    fit = read(FORMS/"fit.json")
    source,_,_,cat = inputs()
    if (worker["job"]!=sha(OUT/"quad_job.json") or worker["rev"]!=STELLA or worker["prefix"]!=PROMPT
        or job["data"]!=sha(OUT/"quad_inputs.npz") or job["scripts"]!=scripts(Path("m24"))
        or job["n"]!=N or tuple(job["seeds"])!=SEEDS or job["reps"]!=PASSES or job["teacher"]!=versions()
        or min(worker["agreement"],worker["full"])<.999 or len(set(worker["shards"]))!=PASSES*2
        or job["parent"]!=sha(FORMS/"fit.json") or extra["source"]!=sha(OUT/"quad_receipt.json")
        or fit["job"]!=source or fit["model"]!=sha(FORMS/"extra.safetensors") or int(sum(cat<3))!=NEW):
        raise ValueError("provenance")
    data = []
    for h in range(2):
        raw = OUT/f"raw{h}.npy"
        target = OUT/f"forms_out{h}.npy"
        if sha(target)!=extra["out"][h] or sha(raw)!=job["raw"][h]:
            raise ValueError("shard")
        x = np.load(target)
        x -= np.load(raw,mmap_mode="r")
        if x.shape!=(NEW,1024) or not np.isfinite(x).all():
            raise ValueError("output")
        data.append(x)
    a,b = data
    one,two = np.zeros(NEW,"f"),np.zeros(NEW,"f")
    report = dict(job=job,worker=worker,shortcut=extra,script=sha(__file__),quant=sha("m24/public_table.py"),
                  numpy=np.__version__,attenuation=[],files={})
    for category in range(3):
        ids = np.flatnonzero(cat==category)
        xy,power = 0.,0.
        for i in range(0,len(ids),4096):
            k = ids[i:i+4096]
            u,v = a[k],b[k]
            xy += np.sum(u*v,dtype="d")
            power += np.sum(u*u+v*v,dtype="d")*.5
        ratio = float(np.clip(xy/power,0.,1.))
        one[ids] = (N-1)/(N-4)*ratio
        two[ids] = (N-1)/(N-4)*(2*ratio/(1+ratio))
        report["attenuation"].append(dict(n=len(ids),ratio=ratio,power=float(power),dot=float(xy)))
    table = load_file(FORMS/"extra.safetensors")
    for name in ARMS:
        q = np.empty((NEW,1024),"i1")
        s = np.empty(NEW,"f")
        for i in range(0,NEW,4096):
            j = min(i+4096,NEW)
            w = table["embeddings"][i:j]*table["weights"][i:j,None]
            if name=="joint":
                y = .5*two[i:j,None]*(a[i:j]+b[i:j])
            else:
                y = one[i:j,None]*(a[i:j] if name=="early" else b[i:j])
            q[i:j],s[i:j] = quant(w+y)
            np.testing.assert_allclose((q[i:j]*s[i:j,None]-(w+y))/s[i:j,None],0.,atol=.501)
        path = OUT/(name+".safetensors")
        if path.exists():
            raise FileExistsError(path)
        save_file(dict(embeddings=q,weights=s),str(path))
        report["files"][name] = sha(path)
        print(name,time.monotonic()-start,flush=True)
    report["seconds"] = time.monotonic()-start
    save(OUT/"fit.json",report)


if __name__=="__main__":
    train()
