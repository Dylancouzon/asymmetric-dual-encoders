"""U47. Ordered pair probes sampled before any geometry or error evaluation."""
from pathlib import Path
import sys
import time
import numpy as np

from public_words import N,OUT as TABLE,sha,read,save,STELLA,PROMPT,inventory,tokenizer
from synthetic import samples,HALF
from dict_worker import teacher
from quad import OUT as PARENT,versions,checkpoint

OUT = TABLE.parent/"geometry"
SEEDS = (20261226,20261227)
SIZE = 65536


def vocab():
    _,_,ptr,ids = inventory()
    return [(i,) for i in range(N)]+[tuple(ids[a:b].tolist()) for a,b in zip(ptr,ptr[1:])]


def prepare():
    info,sequences = samples()
    v = vocab()
    index = {s:i for i,s in enumerate(v)}
    tok = tokenizer()
    cont = [tok.id_to_token(i).startswith("##") for i in range(N)]
    def terms(row):
        pieces = []
        for k in row:
            if cont[k]:
                pieces[-1].append(k)
            else:
                pieces.append([k])
        return [index[tuple(g)] for g in pieces]
    choices,counts = [],[]
    for h,seed in enumerate(SEEDS):
        pool = []
        for seq in sequences[h*HALF:(h+1)*HALF]:
            ids = terms(seq)
            pool.extend(zip(ids,ids[1:]))
        take = np.random.default_rng(seed).choice(len(pool),SIZE,replace=False)
        choices.extend(pool[i] for i in take)
        counts.append(len(pool))
    a = np.asarray(choices,"i4")
    OUT.mkdir(exist_ok=False)
    target = OUT/"pairs.npy"
    with target.open("xb") as f:
        np.save(f,a)
    save(OUT/"job.json",dict(script=sha(__file__),pairs=sha(target),inputs=info,seeds=SEEDS,size=SIZE,
         source=sha("m24/synthetic.py"),table=sha(TABLE/"table.json"),models=sha(PARENT/"models.json"),
         worker=sha("m24/dict_worker.py"),teacher=versions(),pools=counts,distinct=len(set(choices))))
    print("stored",len(choices),counts,flush=True)


def inputs():
    m = read(OUT/"job.json")
    if (m["script"]!=sha(__file__) or m["pairs"]!=sha(OUT/"pairs.npy") or m["source"]!=sha("m24/synthetic.py")
        or m["models"]!=sha(PARENT/"models.json") or m["table"]!=sha(TABLE/"table.json")
        or m["worker"]!=sha("m24/dict_worker.py") or m["teacher"]!=versions()
        or read(TABLE/"table.json")["probe"]["out"]!=sha(TABLE/"isolated.npy")
        or read(PARENT/"models.json")["files"]["weighted"]["sha"]!=sha(PARENT/"weighted.safetensors")):
        raise ValueError("provenance")
    return m,np.load(OUT/"pairs.npy")


def probe():
    job,pairs = inputs()
    v = vocab()
    if pairs.min()<999 or pairs.max()>=len(v) or pairs.shape!=(2*SIZE,2):
        raise ValueError("range")
    rows = [v[a]+v[b] for a,b in pairs]
    encode,t,torch = teacher()
    if (t.DEVICE!="mps" or t.TEACHER_REV!=STELLA or t.QUERY_PREFIX!=PROMPT or t.SPEC.pooling!="mean"):
        raise ValueError("teacher")
    rec = dict(job=sha(OUT/"job.json"),teacher=STELLA,prefix=PROMPT,torch=torch.__version__,parts=[])
    start = time.monotonic()
    def guard(tag,n):
        dt = time.monotonic()-start
        mem = torch.mps.driver_allocated_memory()
        print(tag,n,dt,mem,flush=True)
        if dt>1320 or mem>11*2**30:
            raise ValueError("budget")
    a = encode(rows[:32])
    guard("check",32)
    b = encode(rows[:512])
    guard("check",512)
    if (a*b[:32]).sum(1).min()<.999:
        raise ValueError("agreement")
    key = OUT/"session.json"
    if not key.exists():
        save(key,rec)
    if read(key)!=rec:
        raise ValueError("session")
    for i in range(0,len(rows),8192):
        y,h = checkpoint(OUT,i//8192,sha(key),lambda:encode(rows[i:i+8192]))
        if i==0:
            rec["agreement"] = float((b*y[:512]).sum(1).min())
            if rec["agreement"]<.999:
                raise ValueError("replay")
        rec["parts"].append(h)
        guard("pairs",i+len(y))
    rec["seconds"] = time.monotonic()-start
    save(OUT/"receipt.json",rec)


if __name__=="__main__":
    {"prepare":prepare,"probe":probe}[sys.argv[1]]()
