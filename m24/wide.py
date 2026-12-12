"""U33. Balanced synthetic queries. Send only numeric pieces and raw lengths to the Studio."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from dict_worker import sha,teacher

SEED = 20261213
PASSES = 32
OUT = Path("work/m24/wide")


def groups(n,rng):
    count = (n+3)//4
    three = 4*count-n
    sizes = np.full(count,4,"i4")
    sizes[:three] = 3
    order = rng.permutation(n)
    index = np.full((count,4),n,"i4")
    index[:three,:3] = order[:3*three].reshape(-1,3)
    index[three:] = order[3*three:].reshape(-1,4)
    if not np.array_equal(index[index!=n],order):
        raise ValueError("order")
    return index,order,sizes


def checksum(order):
    return hashlib.sha256(order.astype("<i4").tobytes()).hexdigest()


def add(accum,values,order,sizes):
    centered = values-(sizes.astype("d")@values/len(order)).astype("f")
    for i in range(0,len(order),4096):
        # Locate each word occurrence within its balanced group, with no padded rows.
        part = order[i:i+4096]
        if i==0:
            group = np.repeat(np.arange(len(sizes)),sizes)
        accum[part] += centered[group[i:i+len(part)]]


def check():
    r = np.random.default_rng(SEED)
    for n in (16,17,18,19,4113):
        idx,order,sizes = groups(n,r)
        x = r.normal(size=(len(idx),16)).astype("f")
        y = r.normal(size=x.shape).astype("f")
        a = np.zeros((n,16),"f")
        b = a.copy()
        add(a,x,order,sizes)
        add(b,y,order,sizes)
        z = np.repeat(x-y,sizes,axis=0)
        np.testing.assert_allclose((a-b)[order],z-z.mean(0,dtype="d"),atol=2.e-6)
    print("balanced centering verified",flush=True)


def prepare():
    from safetensors.numpy import load_file
    from blocks import tokenize
    from prepare import REV
    from word_repeat import digest
    from unseen import UNION
    check()
    if digest(UNION)!=json.loads(Path("m24/u16.json").read_text())["bundles"]["union"]["files"]:
        raise ValueError("union")
    OUT.mkdir(exist_ok=False)
    data = json.loads((UNION/"tokenizer.json").read_text())
    vocab = dict(data["model"]["vocab"])
    vocab.update({x["content"]:x["id"] for x in data["added_tokens"]})
    words = sorted((k,t) for t,k in vocab.items() if k>=999 and t.isascii() and t.isalpha())
    idx = np.asarray([k for k,t in words],"i4")
    tok = tokenize()
    pieces = [e.ids[1:-1] for e in tok.encode_batch_fast([t for k,t in words])]
    if any(tok.decode(ids)!=t or 100 in ids for ids,(k,t) in zip(pieces,words,strict=True)):
        raise ValueError("word mapping")
    ptr = np.cumsum([0]+list(map(len,pieces)),dtype="i4")
    ids = np.concatenate(pieces).astype("i4")
    table = load_file(UNION/"model.safetensors")
    w = table["embeddings"]*table["weights"][:,None]
    bias = w[101]+w[102]
    w = np.vstack([w[idx],np.zeros(1024,"f")])
    raw = np.zeros_like(w[:-1])
    n = len(idx)
    lengths,orders = [],[]
    rng = np.random.default_rng(SEED)
    start = time.monotonic()
    for j in range(PASSES):
        a,order,sizes = groups(n,rng)
        r = np.empty((len(a),1024),"f")
        for i in range(0,len(r),4096):
            r[i:i+4096] = w[a[i:i+4096]].sum(1)+bias
        lengths.append(np.linalg.norm(r,axis=1))
        orders.append(checksum(order))
        add(raw,r,order,sizes)
        if j%4==0 or j==1:
            print("lengths",j+1,time.monotonic()-start,flush=True)
    with (OUT/"wide_inputs.npz").open("xb") as f:
        np.savez_compressed(f,idx=idx,ptr=ptr,ids=ids,lengths=np.stack(lengths))
    with (OUT/"raw.npy").open("xb") as f:
        np.save(f,raw/PASSES)
    rec = dict(script=sha(__file__),helper=sha("m24/dict_worker.py"),teacher=sha("m7src/teacher.py"),rev=REV,
               u16=sha("m24/u16.json"),data=sha(OUT/"wide_inputs.npz"),raw=sha(OUT/"raw.npy"),
               seed=SEED,passes=PASSES,n=n,groups=len(a),orders=orders)
    with (OUT/"wide_job.json").open("x") as f:
        json.dump(rec,f,indent=2)
    print(n,len(a),flush=True)


def worker():
    check()
    meta = json.loads(Path("wide_job.json").read_text())
    job = sha("wide_job.json")
    if (meta["script"]!=sha(__file__) or meta["data"]!=sha("wide_inputs.npz")
        or meta["helper"]!=sha("dict_worker.py") or meta["teacher"]!=sha("m7src/teacher.py")
        or os.getloadavg()[0]>26):
        raise ValueError("worker")
    with np.load("wide_inputs.npz") as f:
        lengths,ptr,ids = f["lengths"],f["ptr"],f["ids"]
    n = meta["n"]
    if (len(ptr)!=n+1 or ptr[-1]!=len(ids) or np.diff(ptr).min()<1
        or lengths.shape!=(PASSES,meta["groups"]) or not (lengths>0).all()):
        raise ValueError("shape")
    words = [ids[i:j].tolist() for i,j in zip(ptr,ptr[1:])]+[[]]
    encode,t,torch = teacher()
    if t.TEACHER_REV!=meta["rev"] or t.DEVICE!="mps" or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    root = Path("wide_cache")
    root.mkdir(exist_ok=True)
    rec = dict(job=job,torch=torch.__version__,prefix=t.QUERY_PREFIX,shards=[])
    start = time.monotonic()
    def guard(phase,j):
        elapsed = time.monotonic()-start
        mem,load = torch.mps.driver_allocated_memory(),os.getloadavg()[0]
        print(phase,j,elapsed,mem,load,flush=True)
        if mem>40*2**30 or load>26 or elapsed>2400:
            raise RuntimeError("resource guard")
    total = np.zeros((n,1024),"f")
    rng = np.random.default_rng(SEED)
    for j in range(PASSES):
        a,order,sizes = groups(n,rng)
        if checksum(order)!=meta["orders"][j]:
            raise ValueError("pass order")
        seq = [[k for i in row for k in words[i]] for row in a]
        if j==0:
            small = encode(seq[:32])
            guard("smoke",32)
            large = encode(seq[:512])
            guard("smoke",512)
            rec["agreement"] = float((small*large[:32]).sum(1).min())
            if rec["agreement"]<.999:
                raise ValueError("batch")
        p = root/f"wide{j}.npy"
        stamp = p.with_suffix(".json")
        if not stamp.exists():
            with p.open("xb") as f:
                np.save(f,encode(seq))
            stamp.write_text(json.dumps([job,sha(p)]))
        if json.loads(stamp.read_text())!=[job,sha(p)]:
            raise ValueError("resume")
        y = np.load(p)
        rec["shards"].append(sha(p))
        add(total,y*lengths[j,:,None],order,sizes)
        guard("pass",j+1)
    with open("wide_out.npy","xb") as f:
        np.save(f,total/PASSES)
    rec.update(out=sha("wide_out.npy"),seconds=time.monotonic()-start)
    with open("wide_receipt.json","x") as f:
        json.dump(rec,f,indent=2)
    print(rec["out"],flush=True)


if __name__=="__main__":
    {"prepare":prepare,"worker":worker,"check":check}[sys.argv[1]]()
