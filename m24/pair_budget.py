"""D15. Diagnostic only. Do not train on these outputs or keep individual edges."""
from collections import Counter
import sys
import time
from pathlib import Path
import numpy as np

from natural_input import inputs,sha,read,save,OUT as QUESTIONS
from public_words import N,BASE,STELLA,PROMPT,tokenizer
from dict_worker import teacher
from prepare import ROOT,dataset,get_vectors
from forums import forum,FORUMS

OUT = ROOT/"diagnostic_only_budget"
EDGES = ROOT/"diagnostic_only_edges"
ARMS = ("complete","single","restricted","restricted_exact","exact")
SEED = 20261229


def split(ids,cont):
    groups = []
    for k in ids[1:-1]:
        if groups and cont[k]:
            groups[-1]+=(k,)
        else:
            groups.append((k,))
    return groups


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)


def prepare(tok,w,cont):
    job,rows = inputs()
    if job!=read(Path("m24/u54.json"))["fit"]["job"]:
        raise ValueError("questions")
    counts = Counter(g for row in rows for g in split(row,cont))
    ranked = sorted(counts,key=lambda k:(-counts[k],k))
    added = set([g for g in ranked if len(g)>1][:16384])
    freq = [g for g in ranked if len(g)==1 and tok.id_to_token(g[0]).isalpha()][:32]
    ids = np.asarray([i for i in range(999,N) if tok.id_to_token(i).isascii() and tok.id_to_token(i).isalpha()])
    x = unit(w[ids])
    centers = x[np.random.default_rng(SEED).choice(len(ids),64,replace=False)]
    with np.errstate(all="ignore"):
        for _ in range(12):
            assign = (x@centers.T).argmax(1)
            if len(np.unique(assign))!=64:
                raise ValueError("centers")
            centers = unit(np.stack([x[assign==i].mean(0) for i in range(64)]))
        medoids = ids[(centers@x.T).argmax(1)]
    if not np.isfinite(centers).all() or len(set(medoids))!=64 or len(added)!=16384:
        raise ValueError("representatives")
    return sorted(set(freq)|{(int(k),) for k in medoids}),added


def parts(rows,reps,w):
    group = sorted({k for r in rows for k in r})
    x = []
    for g in group:
        ids,counts = np.unique(g,return_counts=True)
        x.append(np.sqrt(counts.astype("f"))@w[ids])
    with np.errstate(all="ignore"):
        sim = unit(np.stack(x))@unit(w[[k[0] for k in reps]]).T
    if not np.isfinite(sim).all():
        raise ValueError("mapping")
    nearest = {g:g if g in reps else reps[j] for g,j in zip(group,sim.argmax(1),strict=True)}
    keys = set(group)|set(reps)
    for r in rows:
        for a,b in zip(r,r[1:]):
            u,v = nearest[a],nearest[b]
            keys.update((a+v,u+b,u+v,a+b))
    return sorted(keys,key=lambda k:(len(k),k)),nearest


def aggregate(rows,nearest,keys,values,added):
    out = np.zeros((len(ARMS),len(rows),1024),"f")
    index = {g:i for i,g in enumerate(keys)}
    def pair(a,b):
        return values[index[a+b]]-.5*(values[index[a]]+values[index[b]])
    total = single = restricted = 0
    for i,r in enumerate(rows):
        for a,b in zip(r,r[1:]):
            u,v = nearest[a],nearest[b]
            interp = pair(a,v)+pair(u,b)-pair(u,v)
            actual = pair(a,b)
            if (u==a or v==b) and total%257==0:
                np.testing.assert_allclose(interp,actual,atol=1.e-6)
            out[0,i] += interp
            out[4,i] += actual
            total+=1
            if len(a)==len(b)==1:
                single+=1
                out[1,i]+=interp
            if (len(a)==1 or a in added) and (len(b)==1 or b in added):
                restricted+=1
                out[2,i]+=interp
                out[3,i]+=actual
        out[:,i] /= 2*np.sqrt(max(1,len(r)-1))
    return out,dict(total=total,single=single,restricted=restricted)


def collect():
    from safetensors.numpy import load_file
    start = time.monotonic()
    tok = tokenizer()
    cont = [tok.id_to_token(k).startswith("##") for k in range(N)]
    weights = load_file(BASE/"model.safetensors")
    w = weights["embeddings"]*weights["weights"][:,None]
    reps,added = prepare(tok,w,cont)
    encode,t,torch = teacher()
    if t.TEACHER_REV!=STELLA or t.QUERY_PREFIX!=PROMPT or t.DEVICE!="mps" or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    OUT.mkdir(exist_ok=True)
    info = dict(script=sha(__file__),job=sha(QUESTIONS/"job.json"),teacher=sha("m7src/teacher.py"),rev=STELLA,
                prefix=PROMPT,torch=torch.__version__,reps=len(reps),seed=SEED,added=len(added),
                worker=sha("m24/dict_worker.py"),d8=sha("m24/d8.json"))
    fixed = OUT/"fixed.json"
    if not fixed.exists():
        save(fixed,info)
    if read(fixed)!=info or read(Path("m24/d10.json"))["probe"]!=read(EDGES/"meta.json"):
        raise ValueError("input change")
    info["tasks"] = {}
    for task in ("squad","esci",*FORUMS):
        path = OUT/(task+".npy")
        stamp = path.with_suffix(".json")
        texts = (forum if task in FORUMS else dataset)(task)[1]
        _,meta = get_vectors("query_"+task)
        if t.sha_texts(texts)!=meta["query_order"] or meta["prefix"]!=PROMPT:
            raise ValueError("order")
        if stamp.exists():
            rec = read(stamp)
            if rec["job"]!=sha(fixed) or rec["sha"]!=sha(path) or rec["order"]!=meta["query_order"]:
                raise ValueError("resume")
            info["tasks"][task] = rec
            continue
        rows = [split(e.ids,cont) for e in tok.encode_batch_fast(texts)]
        keys,nearest = parts(rows,reps,w)
        values = np.empty((len(keys),1024),"f")
        small = encode(keys[:32])
        large = encode(keys[:512])
        if (small*large[:32]).sum(1).min()<.999:
            raise ValueError("batch")
        print("smoke",task,len(keys),time.monotonic()-start,flush=True)
        for i in range(0,len(keys),4096):
            y = encode(keys[i:i+4096])
            values[i:i+len(y)] = y
            mem = torch.mps.driver_allocated_memory()
            if mem>12*2**30 or time.monotonic()-start>1500:
                raise RuntimeError("budget")
            if i<8192 or i%16384==0:
                print(task,i+len(y),time.monotonic()-start,mem,flush=True)
        out,stats = aggregate(rows,nearest,keys,values,added)
        d8 = EDGES/(task+".npy")
        if sha(d8)!=read(EDGES/"meta.json")["tasks"][task]["sha"]:
            raise ValueError("D8")
        ref = np.load(d8,mmap_mode="r")[0]
        err = float(np.max(np.abs(out[-1]-ref)))
        # fp16 batching can vary across separate teacher runs.
        if not err<.002:
            raise ValueError(("D8 mismatch",err))
        with path.open("xb") as f:
            np.save(f,out)
        info["tasks"][task] = dict(stats,sha=sha(path),order=meta["query_order"],d8_max_abs=err,
                                  job=sha(fixed),n=len(keys))
        save(stamp,info["tasks"][task])
        print(task,stats,err,time.monotonic()-start,flush=True)
        del out,values,keys,nearest
    save(OUT/"meta.json",info)


def load(rec):
    from natural_fit import Forms,representations,normalized
    f = Forms()
    m = read(OUT/"meta.json")
    if m["script"]!=sha(__file__) or m["job"]!=sha(QUESTIONS/"job.json") or m["d8"]!=sha("m24/d8.json"):
        raise ValueError("probes")
    rec.update(probes=m,script=sha(__file__),baseline=sha("m24/u52.json"),
               label="Exploratory only. Privileged Stella evaluation probes. No deployable model.")
    def encode(task,texts,z):
        ids = [e.ids for e in f.model.tok.encode_batch_fast(texts)]
        p,_ = representations(f,ids)
        file = OUT/(task+".npy")
        if sha(file)!=m["tasks"][task]["sha"]:
            raise ValueError("probe")
        out = {"trim":p}
        for k,x in zip(ARMS,np.load(file,mmap_mode="r"),strict=True):
            out[k] = normalized(p+x)
        return out
    return encode


def score():
    from public_eval import evaluate,TASKS
    evaluate("d15",load,[(k,b) for k in ARMS for b in ("trim","v1")]+
             [("restricted","single"),("complete","restricted"),("restricted_exact","restricted")])
    with np.load("m24/u52.npz") as a,np.load("m24/d15.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(a[task+"_trim"],b[task+"_trim"])


if __name__=="__main__":
    {"collect":collect,"score":score}[sys.argv[1]]()
