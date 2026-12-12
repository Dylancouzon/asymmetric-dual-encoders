"""U36. Compile two directed int4 tables against eight manual anchor words."""
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from dict_worker import sha,teacher

OUT = Path("work/m24/anchors")
N = 30522
START = 999
WORDS = ["the","of","to","in","is","and","what","how"]


def prepare():
    from blocks import tokenize
    from prepare import REV
    from universal import MODEL,TOK
    tok = tokenize()
    ids = [tok.token_to_id(w) for w in WORDS]
    if (len(set(ids))!=len(ids) or min(ids)<START
        or any(tok.encode(w).ids!=[101,k,102] for w,k in zip(WORDS,ids,strict=True))):
        raise ValueError("anchors")
    job = dict(script=sha(__file__),teacher=sha("m7src/teacher.py"),helper=sha("m24/dict_worker.py"),
               rev=REV,anchors=ids,v1=MODEL,tokenizer=TOK)
    OUT.mkdir(exist_ok=False)
    with (OUT/"anchor_job.json").open("x") as f:
        json.dump(job,f,indent=2)
    print(job)


def quant(a):
    x = a.reshape(len(a),16,64)
    s = (np.maximum(np.max(np.abs(x),axis=2),1.e-8)/7).astype("f2")
    s = np.maximum(s,np.float16(1.e-7))
    y = (7+np.rint(x/s.astype("f")[:,:,None]).clip(-7,7)).astype("u1")
    code = y[:,:,::2]|(y[:,:,1::2]<<4)
    return code,s


def unpack(code,s):
    x = np.stack([code&15,code>>4],axis=-1).reshape(len(s),16,64)
    if np.max(x)>14:
        raise ValueError("format")
    return ((x.astype("f")-7)*s.astype("f")[:,:,None]).reshape(-1,1024)


def check():
    a = np.random.default_rng(20261215).normal(size=(19,1024)).astype("f")
    a[0] = 0
    c,s = quant(a)
    v = unpack(c,s)
    for i in range(len(a)):
        direct = np.rint(a[i]/np.repeat(s[i].astype("f"),64)).clip(-7,7)
        np.testing.assert_array_equal(direct*np.repeat(s[i].astype("f"),64),v[i])
    print("int4 verified",flush=True)


def worker():
    check()
    p = Path("anchor_job.json")
    job = json.loads(p.read_text())
    if (job["script"]!=sha(__file__) or job["teacher"]!=sha("m7src/teacher.py")
        or job["helper"]!=sha("dict_worker.py") or os.getloadavg()[0]>25):
        raise ValueError("source")
    encode,t,torch = teacher()
    if t.TEACHER_REV!=job["rev"] or t.DEVICE!="mps" or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    head = [t for t in job["anchors"]]
    tok,_ = t.load_teacher(dtype=torch.float16)
    if head!=[tok.convert_tokens_to_ids(w) for w in WORDS]:
        raise ValueError("ids")
    start = time.monotonic()
    def guard(stage,i):
        mem = torch.mps.driver_allocated_memory()
        load,elapsed = os.getloadavg()[0],time.monotonic()-start
        print(stage,i,elapsed,mem,load,flush=True)
        if mem>40*2**30 or load>26 or elapsed>900:
            raise RuntimeError("resources")
    rec = dict(job=sha(p),prefix=t.QUERY_PREFIX,torch=torch.__version__,files={})
    rows = [[k] for k in range(START,N)]
    x = encode(rows[:32])
    guard("smoke",32)
    y = encode(rows[:512])
    guard("smoke",512)
    rec["agreement"] = float((x*y[:32]).sum(1).min())
    if rec["agreement"]<.999:
        raise ValueError("batch")
    single = encode(rows)
    guard("single",len(single))
    root = Path("anchor_cache")
    root.mkdir(exist_ok=True)
    store = {}
    for j,k in enumerate(head):
        for side in range(2):
            name = f"probe{j}_{side}"
            f = root/(name+".npz")
            stamp = f.with_suffix(".json")
            if not stamp.exists():
                seq = [v+[k] if side==0 else [k]+v for v in rows]
                value = encode(seq)-.5*(single+single[k-START])
                q,s = quant(value)
                check_v = unpack(q,s)
                with f.open("xb") as stream:
                    np.savez(stream,q=q,s=s)
                stamp.write_text(json.dumps([rec["job"],sha(f),float(np.linalg.norm(check_v-value)/np.linalg.norm(value))]))
            job_id,h,error = json.loads(stamp.read_text())
            if job_id!=rec["job"] or h!=sha(f) or not error<.25:
                raise ValueError("shard")
            rec["files"][name] = [h,error]
            with np.load(f) as z:
                store[name+"_q"],store[name+"_s"] = z["q"],z["s"]
            guard(name,len(rows))
    out = Path("anchor_out.npz")
    with out.open("xb") as f:
        np.savez(f,**store)
    rec.update(out=sha(out),seconds=time.monotonic()-start)
    with open("anchor_receipt.json","x") as f:
        json.dump(rec,f,indent=2)
    guard("done",out.stat().st_size)


if __name__=="__main__":
    {"worker":worker,"prepare":prepare,"check":check}[sys.argv[1]]()
