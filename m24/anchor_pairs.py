"""U45. Probe every standalone v1 row against representatives chosen from v1 alone."""
from pathlib import Path
import sys
import time
import numpy as np
from public_words import BASE,OUT as TABLE,tokenizer,N,sha,read,save,STELLA,PROMPT
from public_encoder import weights,normalized
from quad import versions
from dict_worker import teacher

OUT = TABLE.parent/"anchor_pairs"
SEED = 20261223
FUNCTIONS = "the of to in is and what how".split()
K = 32


def select():
    tok = tokenizer()
    w = normalized(weights(BASE/"model.safetensors"))
    labels = [tok.id_to_token(i) for i in range(N)]
    ids = np.asarray([i for i in range(999,N) if not labels[i].startswith("##")],"i4")
    available = np.asarray([i for i in ids if labels[i].isalpha() and labels[i].isascii()
                            and labels[i] not in FUNCTIONS],"i4")
    x = w[available]
    n = K-len(FUNCTIONS)
    centers = x[np.random.default_rng(SEED).choice(len(x),n,replace=False)]
    with np.errstate(all="ignore"):
        for _ in range(12):
            similarities = x@centers.T
            if not np.isfinite(similarities).all():
                raise ValueError("cluster")
            assignment = similarities.argmax(1)
            if len(np.unique(assignment))!=n:
                raise ValueError("empty cluster")
            centers = normalized(np.stack([x[assignment==k].mean(0) for k in range(n)]))
        scores = x@centers.T
        medoids = available[np.where(assignment[:,None]==np.arange(n),scores,-np.inf).argmax(0)]
        reps = np.r_[[tok.token_to_id(k) for k in FUNCTIONS],medoids].astype("i4")
        sim = w[ids]@w[reps].T
    if len(np.unique(reps))!=K or not np.isin(reps,ids).all() or not np.isfinite(sim).all():
        raise ValueError("anchors")
    nearest = sim.argmax(1).astype("i4")
    np.testing.assert_array_equal(nearest[np.searchsorted(ids,reps)],np.arange(K))
    np.testing.assert_allclose(sim[::200],w[ids[::200]].astype("d")@w[reps].astype("d").T,atol=1.e-6)
    return ids,reps,nearest


def prepare():
    start = time.monotonic()
    ids,reps,nearest = select()
    table = read(TABLE/"table.json")
    if (table["probe"]["out"]!=sha(TABLE/"isolated.npy") or table["probe"]["job"]["revision"]!=STELLA
        or table["probe"]["job"]["prefix"]!=PROMPT or table["input"]["script"]!=sha("m24/public_words.py")):
        raise ValueError("teacher inputs")
    OUT.mkdir(exist_ok=False)
    p = OUT/"keys.npz"
    with p.open("xb") as f:
        np.savez(f,ids=ids,reps=reps,nearest=nearest)
    save(OUT/"job.json",dict(script=sha(__file__),teacher=versions(),helper=sha("m24/dict_worker.py"),
         encoder=sha("m24/public_encoder.py"),keys=sha(p),table=sha(TABLE/"table.json"),n=len(ids),
         reps=reps.tolist(),seed=SEED,numpy=np.__version__))
    print("prepared",len(ids),len(reps),time.monotonic()-start,flush=True)


def inputs():
    job = read(OUT/"job.json")
    p = OUT/"keys.npz"
    if (job["script"]!=sha(__file__) or job["teacher"]!=versions() or job["helper"]!=sha("m24/dict_worker.py")
        or job["encoder"]!=sha("m24/public_encoder.py") or job["keys"]!=sha(p) or job["seed"]!=SEED
        or job["table"]!=sha(TABLE/"table.json") or read(TABLE/"table.json")["probe"]["out"]!=sha(TABLE/"isolated.npy")):
        raise ValueError("job")
    with np.load(p) as f:
        ids,reps,nearest = f["ids"],f["reps"],f["nearest"]
    if (len(ids)!=job["n"] or reps.tolist()!=job["reps"] or len(reps)!=K or ids.min()<999 or ids.max()>=N
        or len(nearest)!=len(ids) or np.diff(ids).min()<=0 or nearest.min()<0 or nearest.max()>=K):
        raise ValueError("inputs")
    return job,ids,reps,nearest


def shard(root,i,stamp,fn):
    p = root/f"effect{i}.npy"
    m = p.with_suffix(".json")
    if not m.exists():
        with p.open("xb") as f:
            np.save(f,fn())
        save(m,[stamp,sha(p)])
    h = sha(p)
    if read(m)!=[stamp,h]:
        raise ValueError("changed")
    return h,np.load(p,mmap_mode="r")


def smoke():
    import tempfile
    with tempfile.TemporaryDirectory() as root:
        h,x = shard(Path(root),0,"check",lambda:np.eye(10))
        g,y = shard(Path(root),0,"check",lambda:1/0)
        np.testing.assert_array_equal(x,y)
        if h!=g:
            raise ValueError("resume")


def probe():
    smoke()
    job,ids,reps,_ = inputs()
    t0 = np.load(TABLE/"isolated.npy",mmap_mode="r")[:N]
    encode,t,torch = teacher()
    if (t.DEVICE!="mps" or t.TEACHER_REV!=STELLA or t.QUERY_PREFIX!=PROMPT or t.SPEC.pooling!="mean"):
        raise ValueError("teacher")
    start = time.monotonic()
    def guard(tag,n):
        dt = time.monotonic()-start
        mem = torch.mps.driver_allocated_memory()
        print(tag,n,dt,mem,flush=True)
        if dt>6000 or mem>11*2**30:
            raise ValueError("resource guard")
    sample = [[int(k)] for k in ids[np.linspace(0,len(ids)-1,512,dtype=int)]]
    a = encode(sample[:32])
    guard("smoke",32)
    b = encode(sample)
    guard("smoke",512)
    agree = min(float((a*b[:32]).sum(1).min()),float((t0[np.ravel(sample)]*b).sum(1).min()))
    if agree<.999:
        raise ValueError("singleton")
    rec = dict(job=sha(OUT/"job.json"),torch=torch.__version__,prompt=PROMPT,teacher=STELLA,
               agreement=agree,parts=[])
    stamp = OUT/"session.json"
    if not stamp.exists():
        save(stamp,dict(rec,agreement=None))
    if read(stamp)!=dict(rec,agreement=None):
        raise ValueError("session")
    for i in range(2*K):
        anchor = int(reps[i%K])
        def build():
            rows = [[k,anchor] if i<K else [anchor,k] for k in ids.tolist()]
            value = encode(rows)
            if i in (0,K):
                q = encode(rows[:256])
                if (q*value[:256]).sum(1).min()<.999:
                    raise ValueError("pair batch")
            return (value-.5*(t0[ids]+t0[anchor])).astype("f2")
        h,delta = shard(OUT,i,sha(stamp),build)
        v = delta.astype("f")+.5*(t0[ids]+t0[anchor])
        np.testing.assert_allclose(np.linalg.norm(v,axis=1),1.,atol=3.e-4)
        rec["parts"].append(h)
        guard("shard",i+1)
    rec["seconds"] = time.monotonic()-start
    save(OUT/"probe.json",rec)


if __name__=="__main__":
    {"prepare":prepare,"probe":probe,"check":smoke}[sys.argv[1]]()
