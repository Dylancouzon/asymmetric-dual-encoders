"""U46. Fixed marginal teacher effect on U43. No evaluation inputs."""
from pathlib import Path
import time
import numpy as np
from safetensors.numpy import load_file,save_file
from public_words import read,save,sha,inventory,STELLA,PROMPT
from public_table import quant
from deletion import OUT,PARENT,REPS,BATCH,SEEDS,scripts,versions
from quad_table import reliability

ARMS = ("early","late","paired","orthogonal")


def load():
    job = read(OUT/"del_job.json")
    probe = read(OUT/"del_receipt.json")
    parent = read(PARENT/"models.json")
    idx,counts,_,_ = inventory()
    n = len(idx)
    if (job["scripts"]!=scripts(Path("m24")) or job["teacher"]!=versions() or tuple(job["seeds"])!=SEEDS
        or job["n"]!=n or job["reps"]!=REPS or job["data"]!=sha(OUT/"del_inputs.npz")
        or job["parent"]!=sha(PARENT/"models.json") or job["helper"]!=sha("m24/public_encoder.py")
        or parent["files"]["weighted"]["sha"]!=sha(PARENT/"weighted.safetensors")
        or probe["job"]!=sha(OUT/"del_job.json") or probe["teacher"]!=STELLA or probe["prefix"]!=PROMPT
        or probe["agreement"]<.999 or len(set(probe["parts"]))!=2*REPS*((n+BATCH-1)//BATCH)):
        raise ValueError("provenance")
    with np.load(OUT/"del_inputs.npz") as f,np.load(PARENT/"quad_inputs.npz") as g:
        for key in ("ids","ptr"):
            np.testing.assert_array_equal(f[key],g[key])
        np.testing.assert_array_equal(g["idx"],idx)
    base = load_file(PARENT/"weighted.safetensors")
    halves = []
    for h in range(2):
        p = OUT/f"del_out{h}.npy"
        if sha(p)!=probe["out"][h]:
            raise ValueError("outputs")
        x = np.load(p)
        if x.shape!=(n,1024) or not np.isfinite(x).all():
            raise ValueError("shape")
        for i in range(0,n,4096):
            k = idx[i:i+4096]
            x[i:i+len(k)] -= base["embeddings"][k]*base["weights"][k,None]
        x -= x.mean(0,dtype="d").astype("f")
        halves.append(x)
    return idx,counts,base,*halves,dict(job=job,worker=probe,files={})


def train():
    start = time.monotonic()
    idx,counts,base,a,b,rec = load()
    one,two,info = reliability(a,b,idx)
    den = (len(idx)-1)/(len(idx)-4)
    for d in info.values():
        for k in ("one","two"):
            d[k] /= den
    penalty = np.float32(den)*(1+(counts/counts.mean()).astype("f"))
    one /= penalty
    two /= penalty
    rec.update(script=sha(__file__),reliability=info,numpy=np.__version__,mean_count=float(counts.mean()),
               helpers={k:sha("m24/"+k+".py") for k in ("quad_table","public_table")})
    for name in ARMS:
        new = {k:v.copy() for k,v in base.items()}
        power = 0.
        for i in range(0,len(idx),4096):
            s = slice(i,i+4096)
            k = idx[s]
            w = base["embeddings"][k]*base["weights"][k,None]
            if name in ("early","late"):
                u = (a[s] if name=="early" else b[s])*one[s,None]
            else:
                u = (a[s]+b[s])*(.5*two[s,None])
            if name=="orthogonal":
                u -= w*((u*w).sum(1)/np.maximum((w*w).sum(1),1.e-12))[:,None]
                np.testing.assert_allclose((u*w).sum(1),0.,atol=.0003)
            power += np.sum(u*u,dtype="d")
            codes,steps = quant(w+u)
            np.testing.assert_allclose((codes*steps[:,None]-(w+u))/steps[:,None],0.,atol=.501)
            new["embeddings"][k],new["weights"][k] = codes,steps
        p = OUT/(name+".safetensors")
        if p.exists():
            raise FileExistsError(p)
        save_file(new,str(p))
        rec["files"][name] = dict(sha=sha(p),bytes=p.stat().st_size,l2=float(np.sqrt(power)))
        print("trained",name,rec["files"][name],time.monotonic()-start,flush=True)
    rec["seconds"] = time.monotonic()-start
    save(OUT/"models.json",rec)


if __name__=="__main__":
    train()
