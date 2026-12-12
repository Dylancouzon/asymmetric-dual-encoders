"""U31. Concurrent closed-loop timing with native rescoring and the same client."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import platform
import threading
import time

import numpy as np
import native_search as native
from compare import SEED
from word_native import NativeZero,sha
import subprocess
import sys
import local_audit
from screen import TASKS,TextEmbedding,load_task,static
from universal import BASE,base

CELLS = list(itertools.product(("v1","native4","native8"),(1,4),(10,100)))
FILE = Path("m24/u31_speed.json")


def stats(samples):
    out = {}
    for j,(name,n,k) in enumerate(CELLS):
        a = samples[:,j]
        wall = (a[:,:,2].max(1)-a[:,:,0].min(1))*1.e-9
        interval = (a[:,:,2]-a[:,:,0])*1.e-6
        cpu = (a[:,:,1]-a[:,:,0])*1.e-6
        if not (interval>cpu).all() or not (cpu>0).all():
            raise ValueError("timer")
        out[f"{name}_{n}_{k}"] = dict(queries_s=interval.size/wall.sum(),
            passes_qps=(interval.shape[1]/wall).tolist(),ms=np.percentile(interval,[50,95]).tolist(),
            encode_ms=np.percentile(cpu,[50,95]).tolist(),passes_ms=np.percentile(interval,[50,95],axis=1).T.tolist())
    return out


def measure(client):
    if FILE.exists() or FILE.with_suffix(".npz").exists():
        raise FileExistsError(FILE)
    first = native.snapshot(client)
    prior = json.loads(Path("m24/e2e.json").read_text())
    quality = json.loads(Path("m24/u31.json").read_text())
    base()
    four,eight = NativeZero(4),NativeZero(8)
    fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(BASE),local_files_only=True)
    if (first!=prior["graph"] or first["status"]!="green" or quality["build"]!=four.info or four.info!=eight.info or
        sha(static.__file__)!=quality["fastembed"] or sha("m24/u31.npz")!=quality["paired"]):
        raise ValueError("assets")
    texts = []
    for task in TASKS:
        q = load_task(task)[1]
        texts.extend(q[j] for j in np.random.default_rng(SEED).permutation(len(q))[:128])
    if hashlib.sha256(json.dumps(texts).encode()).hexdigest()!=prior["panel"]:
        raise ValueError("panel")
    params = native.m.SearchParams(hnsw_ef=256,quantization=native.m.QuantizationSearchParams(rescore=True,oversampling=4.))
    calls = {"native4":four.encode,"native8":eight.encode,"v1":lambda s:next(fe.query_embed(s))}
    def one(fn,k,text):
        start = time.perf_counter_ns()
        v = fn(text)
        mid = time.perf_counter_ns()
        r = client.query_points(native.NAME,query=v.tolist(),using="dense",limit=k,search_params=params,
                                with_payload=False,with_vectors=False)
        hits = [(p.id,p.score) for p in r.points]
        end = time.perf_counter_ns()
        if len({i for i,_ in hits})!=k or not np.isfinite(v).all():
            raise ValueError("response")
        return start,mid,end
    for fn in calls.values():
        for k in (10,100):
            for text in texts[::32]:
                one(fn,k,text)
    rng = np.random.default_rng(SEED)
    a = np.zeros((4,len(CELLS),len(texts),3),"i8")
    order = np.empty((4,len(CELLS)),"i4")
    indexes = np.empty((4,len(texts)),"i4")
    def lane(sync,dest,seq,fn,k):
        sync.wait(timeout=30)
        for i in seq:
            dest[i] = one(fn,k,texts[i])
    with ThreadPoolExecutor(max_workers=4) as executor:
        for rep in range(len(a)):
            order[rep] = rng.permutation(len(CELLS))
            indexes[rep] = rng.permutation(len(texts))
            for j in order[rep]:
                name,n,k = CELLS[j]
                sync = threading.Barrier(n)
                jobs = [executor.submit(lane,sync,a[rep,j],indexes[rep,i::n],calls[name],k) for i in range(n)]
                for job in jobs:
                    job.result()
                print("finished",rep,j,CELLS[j],flush=True)
    if native.snapshot(client)!=first:
        raise ValueError("changed graph")
    a -= a[:,:,:,0].min()
    metrics = stats(a)
    with FILE.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,raw=a,order=order,indexes=indexes)
    rec = dict(label="Warm local loopback, no payload, four threads share Python process and gRPC client.",
               script=sha(__file__),launcher=sha("m24/native_search.py"),quality=sha("m24/u31.json"),
               graph=first,prior=sha("m24/e2e.json"),fastembed=sha(static.__file__),qdrant=sha(native.BINARY),
               server=client.info().version,client=version("qdrant-client"),python=platform.python_version(),
               platform=platform.platform(),panel=prior["panel"],params=params.model_dump(mode="json"),
               seed=SEED,cells=CELLS,receipt=sha(FILE.with_suffix(".npz")),metrics=metrics)
    rec["memory_script"] = sha("m24/local_audit.py")
    rec["memory"] = []
    for name in ("v1","native4","native8","native8","native4","v1"):
        report = subprocess.check_output([sys.executable,__file__,name],input=json.dumps(texts),text=True)
        rec["memory"].append(dict(name=name,**json.loads(report)))
        print(name,rec["memory"][-1],flush=True)
    with FILE.open("x") as f:
        json.dump(rec,f,indent=2,allow_nan=False)
    for k,v in metrics.items():
        print(k,np.round(v["ms"],4),round(v["queries_s"]),flush=True)


if __name__=="__main__":
    if len(sys.argv)>1:
        name = sys.argv[1]
        if name!="v1":
            local_audit.ExperimentalZero = lambda:NativeZero(int(name[-1]))
        local_audit.memory(name)
    else:
        native.measure = measure
        native.main()
