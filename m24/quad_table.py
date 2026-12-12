"""U43. Aggregate disjoint synthetic fits. Save fixed query tables before any scoring."""
from pathlib import Path
import time
import numpy as np
from safetensors.numpy import load_file,save_file
from public_words import inventory,N,M
from public_table import quant
from quad import OUT,TABLE,SEEDS,REPS,sha,read,save,scripts,versions,PROMPT,STELLA

ARMS = ("weighted","first","second","unprotected","expanded")


def inputs():
    job = read(OUT/"quad_job.json")
    worker = read(OUT/"quad_receipt.json")
    if (job["scripts"]!=scripts(Path("m24")) or job["teacher"]!=versions()
        or job["table"]!=sha(TABLE/"table.json") or job["encoder"]!=sha("m24/public_encoder.py")
        or job["data"]!=sha(OUT/"quad_inputs.npz") or tuple(job["seeds"])!=SEEDS or job["reps"]!=REPS
        or worker["job"]!=sha(OUT/"quad_job.json") or worker["rev"]!=STELLA or worker["prefix"]!=PROMPT
        or min(worker["agreement"],worker["full"])<.999 or len(set(worker["shards"]))!=2*REPS
        or len(set(job["orders"]))!=2*REPS or read(TABLE/"table.json")["table"]!=sha(TABLE/"plain.safetensors")):
        raise ValueError("worker inputs")
    idx,counts,ptr,ids = inventory()
    with np.load(OUT/"quad_inputs.npz") as f:
        np.testing.assert_array_equal(f["idx"],idx)
        np.testing.assert_array_equal(f["ids"],np.r_[idx[idx<N],ids])
        np.testing.assert_array_equal(f["ptr"],np.r_[np.arange(len(idx)-M),len(idx)-M+ptr])
    data = []
    for h in range(2):
        p = OUT/f"raw{h}.npy"
        q = OUT/f"quad_out{h}.npy"
        if sha(p)!=job["raw"][h] or sha(q)!=worker["out"][h]:
            raise ValueError("worker outputs")
        y = np.load(q)
        y -= np.load(p,mmap_mode="r")
        if (y.shape!=(len(idx),1024) or not np.isfinite(y).all()
            or np.abs(y.mean(0,dtype="d")).max()>1.e-5):
            raise ValueError("updates")
        data.append(y)
    return idx,counts,*data,dict(job=job,worker=worker)


def reliability(a,b,idx):
    n = len(idx)
    scale = (n-1)/(n-4)
    one,two = np.zeros(n,"f"),np.zeros(n,"f")
    report = {}
    for tag,mask in [("old",idx<N),("added",idx>=N)]:
        where = np.flatnonzero(mask)
        xy,energy = 0.,0.
        for p in range(0,len(where),4096):
            k = where[p:p+4096]
            x,y = a[k],b[k]
            xy += (x*y).sum(dtype="d")
            energy += ((x*x).sum(dtype="d")+(y*y).sum(dtype="d"))/2
        r = float(np.clip(xy/energy,0.,1.))
        one[where] = scale*r
        two[where] = scale*2*r/(1+r)
        report[tag] = dict(n=len(where),ratio=r,dot=float(xy),energy=float(energy),
                           one=float(one[where[0]]),two=float(two[where[0]]))
    return one,two,report


def test():
    a = np.r_[np.ones((3,4)),np.ones((2,4))]
    b = a.copy()
    b[:3] *= -1
    b[3:] *= 2
    u,v,_ = reliability(a,b,np.array([1,2,3,N,N+1]))
    np.testing.assert_allclose(u,[0]*3+[4*.8]*2)
    np.testing.assert_allclose(v,[0]*3+[4*8/9]*2)


def train():
    test()
    t = time.monotonic()
    idx,counts,a,b,rec = inputs()
    one,two,rec["reliability"] = reliability(a,b,idx)
    d = (counts/counts.mean()).astype("f")
    rec.update(script=sha(__file__),quant=sha("m24/public_table.py"),mean=float(counts.mean()),
               files={},numpy=np.__version__)
    base = load_file(TABLE/"plain.safetensors")
    for name in ARMS:
        data = {k:v.copy() for k,v in base.items()}
        s = dict(first=one/(1+d),second=one/(1+d),weighted=two/(1+d),
                 unprotected=two,expanded=two*(idx>=N))[name]
        movement = 0.
        for i in range(0,len(idx),4096):
            j = min(i+4096,len(idx))
            x = a[i:j] if name=="first" else b[i:j] if name=="second" else .5*(a[i:j]+b[i:j])
            update = x*s[i:j,None]
            move = s[i:j]>0
            if not move.any():
                continue
            k = idx[i:j][move]
            rows = base["embeddings"][k]*base["weights"][k,None]+update[move]
            codes,scale = quant(rows)
            data["embeddings"][k] = codes
            data["weights"][k] = scale
            movement += (update*update).sum(dtype="d")
            np.testing.assert_allclose((codes*scale[:,None]-rows)/scale[:,None],0.,atol=.501)
        if name=="expanded":
            for key in base:
                np.testing.assert_array_equal(data[key][:N],base[key][:N])
        p = OUT/(name+".safetensors")
        if p.exists():
            raise FileExistsError(p)
        save_file(data,str(p))
        rec["files"][name] = dict(sha=sha(p),bytes=p.stat().st_size,l2=float(np.sqrt(movement)))
        print(name,rec["files"][name],time.monotonic()-t,flush=True)
    rec["seconds"] = time.monotonic()-t
    save(OUT/"models.json",rec)


if __name__=="__main__":
    train()
