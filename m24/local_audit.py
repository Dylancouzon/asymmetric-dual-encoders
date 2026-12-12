"""U29. Independent request replay checks and model memory from fresh interpreters."""
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import psutil
from local_zero import ExperimentalZero,PATHS,sha
from screen import TASKS,TextEmbedding,load_task
from universal import BASE,base
from compare import SEED


def memory(name):
    texts = json.load(sys.stdin)
    process = psutil.Process()
    gc.collect()
    before = process.memory_full_info()
    start = time.monotonic()
    if name=="v1":
        fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(BASE.resolve()),local_files_only=True)
        encode = lambda s:next(fe.query_embed(s))
    else:
        encode = ExperimentalZero().encode
    query = encode(texts[0])
    elapsed = time.monotonic()-start
    for text in texts:
        np.testing.assert_allclose(np.linalg.norm(encode(text)),1.,atol=1.e-6)
    gc.collect()
    after = process.memory_full_info()
    print(json.dumps(dict(ready_sec=elapsed,rss_change=after.rss-before.rss,uss_change=after.uss-before.uss)))


def verify():
    base()
    p = Path("m24/u29_speed.json")
    r = json.loads(p.read_text())
    with np.load(p.with_suffix(".npz")) as f:
        if r["receipt"]!=sha(p.with_suffix(".npz")) or r["script"]!=sha("m24/local_speed.py"):
            raise ValueError("hash")
        x = f["raw"]
        if x.shape!=(4,8,512,3) or not (np.diff(x,axis=3)>0).all():
            raise ValueError("timings")
        for k,n in [("order",8),("indexes",512)]:
            for row in f[k]:
                np.testing.assert_array_equal(np.sort(row),np.arange(n))
    for i,(a,c,k) in enumerate(r["cells"]):
        v = r["metrics"][f"{a}_{c}_{k}"]
        first,mid,last = x[:,i].transpose(2,0,1)
        elapsed = last.max(axis=1)-first.min(axis=1)
        np.testing.assert_allclose(1.e9*512/elapsed,v["passes_qps"],atol=1.e-9,rtol=0)
        np.testing.assert_allclose(1.e9*2048/sum(elapsed),v["queries_s"],atol=1.e-9,rtol=0)
        for name,data in [("ms",last-first),("encode_ms",mid-first)]:
            np.testing.assert_allclose(np.quantile(data,[.5,.95])/1.e6,v[name],atol=1.e-10,rtol=0)
        np.testing.assert_allclose(np.quantile(last-first,[.5,.95],axis=1).T/1.e6,v["passes_ms"],atol=1.e-10,rtol=0)
    texts = []
    for task in TASKS:
        q = load_task(task)[1]
        texts += [q[i] for i in np.random.default_rng(SEED).permutation(len(q))[:128]]
    payload = json.dumps(texts)
    if hashlib.sha256(payload.encode()).hexdigest()!=r["panel"]:
        raise ValueError("panel")
    out = dict(script=sha(__file__),timing=sha(p),bytes=dict(local=sum(p.stat().st_size for p in PATHS.values()),
               v1=sum((BASE/k).stat().st_size for k in ("model.safetensors","tokenizer.json"))),runs=[])
    for name in ("v1","local","local","v1"):
        result = subprocess.check_output([sys.executable,__file__,name],input=payload,text=True)
        out["runs"].append(dict(name=name,**json.loads(result)))
        print(out["runs"][-1],flush=True)
    with Path("m24/u29_audit.json").open("x") as f:
        json.dump(out,f,indent=2)


if __name__=="__main__":
    if len(sys.argv)==2:
        memory(sys.argv[1])
    else:
        verify()
