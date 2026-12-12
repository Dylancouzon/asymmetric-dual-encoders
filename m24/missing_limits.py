"""D14 only. Never turn development probes into a dictionary or training inputs."""
from collections import Counter
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
from public_words import OUT as TABLE,N,inventory,read,save,sha,STELLA,PROMPT
from public_encoder import PublicZero,weights,normalized,matrix
from public_table import quant
from quad import OUT as PARENT,versions
from prepare import dataset,get_vectors
from forums import FORUMS,forum
from dict_worker import teacher

OUT = TABLE.parent/"diagnostic_only_missing"
SEED = 20261228
ARMS = ("alpha","all","context")
TASKS = ("squad","esci",*FORUMS)


def texts_hash(texts):
    return hashlib.sha256(b"".join(t.encode()+b"\x00" for t in texts)).hexdigest()


def load():
    m = read(PARENT/"models.json")
    if (m["job"]["table"]!=sha(TABLE/"table.json") or read(TABLE/"table.json")["probe"]["out"]!=sha(TABLE/"isolated.npy")
        or m["files"]["weighted"]["sha"]!=sha(PARENT/"weighted.safetensors") or m["job"]["encoder"]!=sha("m24/public_encoder.py")):
        raise ValueError("U43")
    return PublicZero(),weights(PARENT/"weighted.safetensors"),m


def groups(row,cont):
    result = []
    for k in row[1:-1]:
        if result and cont[k]:
            result[-1] += (k,)
        else:
            result.append((k,))
    return result


def rounded(x):
    q,s = quant(x)
    return q*s[:,None]


def distinct(r,n,size,k):
    x = r.integers(n,size=(size,k))
    while True:
        bad = (np.diff(np.sort(x,axis=1),axis=1)==0).any(1)
        if not bad.any():
            return x
        x[bad] = r.integers(n,size=(bad.sum(),k))


def collect():
    start = time.monotonic()
    model,w,build = load()
    idx,_,ptr,ids = inventory()
    keys = [(i,) for i in range(N)]+[tuple(ids[a:b].tolist()) for a,b in zip(ptr,ptr[1:])]
    t = np.load(TABLE/"isolated.npy",mmap_mode="r")[:N]
    r = np.random.default_rng(SEED)
    rec = dict(label="Development only. No training use.",script=sha(__file__),model=sha(PARENT/"models.json"),
               helpers={k:sha("m24/"+k+".py") for k in ("dict_worker","public_encoder","public_table","prepare","forums")},
               teacher=versions(),seed=SEED,tasks={})
    data,unknown = {},set()
    for task in TASKS:
        texts = (forum if task in FORUMS else dataset)(task)[1]
        rows = [groups(e.ids,model.cont) for e in model.tok.encode_batch_fast(texts)]
        _,meta = get_vectors("query_"+task)
        if texts_hash(texts)!=meta["query_order"]:
            raise ValueError("order")
        data[task] = rows
        rec["tasks"][task] = dict(order=meta["query_order"])
        unknown.update(g for row in rows for g in row if len(g)>1 and 100 not in g and g not in model.keys)
    todo = sorted(unknown)
    n = len(todo)
    print("diagnostic group count",n,flush=True)
    encode,teacher_module,torch = teacher()
    if (teacher_module.DEVICE!="mps" or teacher_module.TEACHER_REV!=STELLA or teacher_module.QUERY_PREFIX!=PROMPT
        or teacher_module.SPEC.pooling!="mean"):
        raise ValueError("teacher")
    rec.update(torch=torch.__version__,n=n,prefix=PROMPT,rev=STELLA)
    def guard(tag,n):
        dt = time.monotonic()-start
        mem = torch.mps.driver_allocated_memory()
        print(tag,n,dt,mem,flush=True)
        if dt>1500 or mem>11*2**30:
            raise ValueError("cap")
    a = encode(todo[:32])
    guard("check",32)
    b = encode(todo[:512])
    guard("check",512)
    if (a*b[:32]).sum(1).min()<.999:
        raise ValueError("batch")
    isolated = encode(todo)
    guard("singletons",n)
    v = matrix(todo,N)@model.w[:N]
    bias = model.w[101]+model.w[102]
    mag = np.linalg.norm(v+bias,axis=1,keepdims=True)
    avg = np.stack([t[list(g)].mean(0) for g in todo])
    lexical = rounded(v+.5*mag*(isolated-avg))
    context = idx[distinct(r,len(idx),8192,4)]
    raw = model.w[context].sum(1)+bias
    y = encode([sum((keys[k] for k in row),()) for row in context])
    center = (y*np.linalg.norm(raw,axis=1,keepdims=True)-raw).mean(0,dtype="d").astype("f")
    del raw,y
    guard("center",8192)
    delta = np.zeros_like(lexical)
    for j in range(32):
        c = idx[distinct(r,len(idx),n,3)]
        pos = r.integers(4,size=n)
        probe = []
        for g,k,terms in zip(todo,pos,c,strict=True):
            row = [keys[u] for u in terms]
            row.insert(k,g)
            probe.append(sum(row,()))
        raw = model.w[c].sum(1)+bias+lexical
        delta += encode(probe)*np.linalg.norm(raw,axis=1,keepdims=True)-raw-center
        guard("pass",j+1)
    scale = build["reliability"]["added"]["one"]
    extra = rounded(lexical+delta*(scale/32))
    mapping = {g:i+len(w) for i,g in enumerate(todo)}
    alpha = {g:i for g,i in mapping.items() if model.parse([101,*g,102])[1]}
    rec.update(scale=scale,alpha=len(alpha))
    OUT.mkdir(exist_ok=False)
    for task,rows in data.items():
        def vector(lookup,terms):
            transformed,changes,active = [],[],[]
            for row in rows:
                seq = [101]
                changed = False
                for g in row:
                    if g in lookup:
                        seq.append(lookup[g])
                        changed = True
                    elif g in model.keys:
                        seq.append(model.keys[g])
                    else:
                        seq.extend(g)
                transformed.append(seq+[102])
                remaining = [g for g in row if g not in lookup and g not in model.keys and g in alpha]
                changes.append(model.adjust(Counter(remaining)))
                active.append(changed)
            x = matrix(transformed,len(w)+len(terms))
            raw = x[:,:len(w)]@w+x[:,len(w):]@terms
            return normalized(raw+np.stack(changes)),int(sum(active))
        base,_ = vector({},lexical)
        outputs = {}
        for k,g,term in zip(ARMS,[alpha,mapping,mapping],[lexical,lexical,extra],strict=True):
            result,count = vector(g,term)
            outputs[k] = result
            rec["tasks"][task][k] = count
        # Save normalized query outputs, never the term probes or missing strings.
        path = OUT/(task+".npz")
        with path.open("xb") as f:
            np.savez_compressed(f,base=base,**outputs)
        rec["tasks"][task]["sha"] = sha(path)
    rec["seconds"] = time.monotonic()-start
    save(OUT/"meta.json",rec)


def score():
    from public_eval import evaluate
    def loader(rec):
        model,w,_ = load()
        m = read(OUT/"meta.json")
        if m["script"]!=sha(__file__) or m["model"]!=sha(PARENT/"models.json") or m["teacher"]!=versions():
            raise ValueError("diagnostic")
        rec.update(label=m["label"],diagnostic=m,u43=sha("m24/u43.json"))
        def encode(task,texts,z):
            path = OUT/(task+".npz")
            if texts_hash(texts)!=m["tasks"][task]["order"] or sha(path)!=m["tasks"][task]["sha"]:
                raise ValueError("order")
            _,x,d = model.parts(texts)
            v = normalized(x@w+d)
            with np.load(path) as f:
                np.testing.assert_allclose(f["base"],v,atol=1.e-6)
                return dict(weighted=v,**{k:f[k] for k in ARMS})
        return encode
    evaluate("d14",loader,[(k,b) for k in ARMS for b in ("weighted","v1")]+[("all","alpha"),("context","all")])
    with np.load("m24/d14.npz") as new,np.load("m24/u43.npz") as old:
        for task in TASKS:
            np.testing.assert_array_equal(new[task+"_weighted"],old[task+"_weighted"])


if __name__=="__main__":
    {"collect":collect,"score":score}[sys.argv[1]]()
