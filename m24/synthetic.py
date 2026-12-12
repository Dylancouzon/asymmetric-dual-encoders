"""U44. Synthetic questions from isolated public probes. No question corpus."""
from pathlib import Path
import sys
import time
import numpy as np

from public_words import OUT as BASE,N,read,sha,save,inventory,tokenizer,PROMPT,STELLA
from dict_worker import teacher
from quad import versions

OUT = BASE.parent/"synthetic"
SEEDS = (20261221,20261222)
HALF = 32768


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-9)


def grammar(tok):
    options = ("what why how when who where which is are can do does should will",
               "the a an my this that", "of to from with for in about on without between and or than by",
               "is are does can did do was would has should will", "?")
    groups = [[tok.token_to_id(t) for t in group.split()] for group in options]
    if any(k is None or k<999 for g in groups for k in g):
        raise ValueError("grammar")
    def render(parts,r):
        def draw(k):
            group = groups[k]
            return group[r.integers(len(group))]
        if r.integers(3)==0:
            return [i for word in parts for i in word]
        prefix = draw(0)
        out = [prefix]
        if prefix in groups[0][:7] and r.random()<.8:
            out.append(draw(3))
        if r.random()<.6:
            out.append(draw(1))
        out.extend(parts[0])
        for word in parts[1:]:
            if r.random()<.5:
                out.append(draw(2))
                if r.random()<.3:
                    out.append(draw(1))
            out.extend(word)
        if r.random()<.65:
            out.append(draw(4))
        return out
    return render


def generate():
    start = time.monotonic()
    tok = tokenizer()
    idx,counts,ptr,ids = inventory()
    inp = read(BASE/"table.json")
    if (inp["probe"]["out"]!=sha(BASE/"isolated.npy") or inp["input"]!=read(BASE/"input.json")):
        raise ValueError("probes")
    seq = [[k] for k in range(N)]+[ids[i:j].tolist() for i,j in zip(ptr,ptr[1:])]
    eligible = np.array([k>=N or len(tok.id_to_token(k))>=4 for k in idx])
    words = idx[eligible]
    freq = np.sqrt(counts[eligible].astype("d"))
    freq /= freq.sum()
    t = np.load(BASE/"isolated.npy",mmap_mode="r")
    center = t[words].mean(0,dtype="d").astype("f")
    x = t[words]
    x -= center
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    render = grammar(tok)
    queries,content,types = [],[],[]
    for seed in SEEDS:
        r = np.random.default_rng(seed)
        heads = np.where(r.integers(2,size=HALF),r.choice(len(words),HALF,p=freq),r.integers(len(words),size=HALF))
        for i in range(0,HALF,256):
            anchors = heads[i:i+256]
            pool = r.choice(len(words),4096,replace=False)
            with np.errstate(all="ignore"):
                scores = x[anchors]@x[pool].T
            if not np.isfinite(scores).all():
                raise ValueError("cosine")
            if i==0:
                np.testing.assert_allclose(scores[:8,:32],x[anchors[:8]].astype("d")@x[pool[:32]].astype("d").T,atol=1.e-6)
            scores[anchors[:,None]==pool] = -np.inf
            best = np.argsort(-scores,axis=1,kind="stable")[:,:24]
            for head,positions in zip(anchors,best,strict=True):
                related = int(r.integers(2))
                options = pool[positions] if related else pool[pool!=head]
                key = np.r_[head,r.choice(options,r.integers(1,7),replace=False)]
                if len(np.unique(key))!=len(key):
                    raise ValueError("duplicate")
                key = words[r.permutation(key)]
                parts = [seq[k] for k in key]
                row = render(parts,r)
                queries.append(row)
                content.append(key)
                types.append([related,len(row)!=sum(map(len,parts))])
            if i in (0,256) or i%8192==7936:
                print("queries",len(queries),time.monotonic()-start,flush=True)
            if time.monotonic()-start>600:
                raise ValueError("preparation budget")
    if len(queries)!=HALF*2 or max(map(len,queries))>400:
        raise ValueError("size")
    for i in range(0,len(queries),512):
        subset = queries[i:i+512]
        texts = tok.decode_batch(subset)
        for a,b in zip(subset,tok.encode_batch_fast(texts),strict=True):
            if b.ids!=[101,*a,102]:
                raise ValueError("round trip")
    def pointer(rows):
        return np.cumsum([0]+list(map(len,rows)),dtype="i4")
    OUT.mkdir(exist_ok=False)
    p = OUT/"sequences.npz"
    with p.open("xb") as f:
        np.savez_compressed(f,ids=np.concatenate(queries).astype("i4"),ptr=pointer(queries),
                            keys=np.concatenate(content).astype("i4"),kp=pointer(content),types=np.array(types,"i1"))
    save(OUT/"inputs.json",dict(script=sha(__file__),table=sha(BASE/"table.json"),seeds=SEEDS,
             data=sha(p),n=len(queries),numpy=np.__version__,elapsed=time.monotonic()-start,
             totals=np.sum(types,axis=0).tolist(),eligible=len(words)))
    print("complete",time.monotonic()-start,flush=True)


def samples():
    rec = read(OUT/"inputs.json")
    p = OUT/"sequences.npz"
    if (rec["script"]!=sha(__file__) or rec["table"]!=sha(BASE/"table.json") or tuple(rec["seeds"])!=SEEDS
        or rec["data"]!=sha(p) or rec["n"]!=2*HALF):
        raise ValueError("inputs")
    with np.load(p) as f:
        ptr,ids = f["ptr"],f["ids"]
    if (ptr[0]!=0 or ptr[-1]!=len(ids) or len(ptr)!=2*HALF+1 or np.diff(ptr).min()<2
        or ids.min()<999 or ids.max()>=N):
        raise ValueError("shape")
    return rec,[ids[i:j].tolist() for i,j in zip(ptr,ptr[1:])]


def probe():
    rec,rows = samples()
    encode,t,torch = teacher()
    if (t.DEVICE!="mps" or t.TEACHER_REV!=STELLA or t.SPEC.pooling!="mean" or t.QUERY_PREFIX!=PROMPT):
        raise ValueError("teacher")
    info = dict(inputs=rec,helper=sha("m24/dict_worker.py"),teacher=versions(),prefix=PROMPT,
                rev=STELLA,torch=torch.__version__,parts=[])
    start = time.monotonic()
    def guard(tag,n):
        dt = time.monotonic()-start
        mem = torch.mps.driver_allocated_memory()
        print(tag,n,dt,mem,flush=True)
        if dt+rec["elapsed"]>1500 or mem>11*2**30:
            raise ValueError("budget")
    x = encode(rows[:32])
    guard("smoke",32)
    y = encode(rows[:512])
    guard("smoke",512)
    if (x*y[:32]).sum(1).min()<.999:
        raise ValueError("batch")
    stamp = OUT/"job.json"
    if not stamp.exists():
        save(stamp,info)
    if read(stamp)!=info:
        raise ValueError("job")
    target = np.empty((len(rows),1024),"f")
    for i in range(0,len(rows),4096):
        p = OUT/f"sample{i}.npy"
        marker = p.with_suffix(".json")
        if not marker.exists():
            with p.open("xb") as f:
                np.save(f,encode(rows[i:i+4096]))
            save(marker,[sha(stamp),sha(p)])
        if read(marker)!=[sha(stamp),sha(p)]:
            raise ValueError("batch")
        target[i:i+4096] = np.load(p)
        info["parts"].append(sha(p))
        guard("processed",i+4096)
    info["agreement"] = float((target[:512]*y).sum(1).min())
    if info["agreement"]<.999:
        raise ValueError("batch")
    p = OUT/"target.npy"
    with p.open("xb") as f:
        np.save(f,target)
    info.update(out=sha(p),elapsed=time.monotonic()-start)
    save(OUT/"probe.json",info)


if __name__=="__main__":
    {"generate":generate,"probe":probe}[sys.argv[1]]()
