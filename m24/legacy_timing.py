"""U53. Reuse U49 launcher, graph checks and timing analysis for production cost estimates."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

import numpy as np
from qdrant_client import models as m

import local_audit
import native_timing as harness
from native_timing import snapshot,SEED,NAME,BINARY,TASKS,TextEmbedding,load_task,static,BASE,base
from legacy_native import LegacyZero,sha

NAMES = ["v1","legacy4","legacy8"]
CELLS = list(itertools.product(NAMES,(1,4),(10,100)))
FILE = Path("m24/u53_speed.json")
harness.CELLS = CELLS

def measure(client):
    if FILE.exists() or FILE.with_suffix(".npz").exists():
        raise FileExistsError(FILE)
    first = snapshot(client)
    prior = json.loads(Path("m24/e2e.json").read_text())
    quality = json.loads(Path("m24/u53.json").read_text())
    base()
    four,eight = LegacyZero(NAMES[1]),LegacyZero(NAMES[2])
    fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(BASE),local_files_only=True)
    if (first!=prior["graph"] or first["status"]!="green" or quality["build"]!=four.info or four.info!=eight.info or
        sha(static.__file__)!=quality["fastembed"] or sha("m24/u53.npz")!=quality["paired"]):
        raise ValueError("assets")
    texts = []
    for task in TASKS:
        q = load_task(task)[1]
        texts.extend(q[j] for j in np.random.default_rng(SEED).permutation(len(q))[:128])
    if hashlib.sha256(json.dumps(texts).encode()).hexdigest()!=prior["panel"]:
        raise ValueError("panel")
    params = m.SearchParams(hnsw_ef=256,quantization=m.QuantizationSearchParams(rescore=True,oversampling=4.))
    calls = {NAMES[1]:four.encode,NAMES[2]:eight.encode,"v1":lambda s:next(fe.query_embed(s))}
    def one(fn,k,text):
        start = time.perf_counter_ns()
        v = fn(text)
        mid = time.perf_counter_ns()
        r = client.query_points(NAME,query=v.tolist(),using="dense",limit=k,search_params=params,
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
    if snapshot(client)!=first:
        raise ValueError("changed graph")
    a -= a[:,:,:,0].min()
    metrics = harness.stats(a)
    with FILE.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,raw=a,order=order,indexes=indexes)
    rec = dict(reference=sha("m24/u49_speed.json"),label="Warm local loopback, no payload, four threads share Python process and gRPC client.",
               script=sha(__file__),launcher=sha(harness.__file__),quality=sha("m24/u53.json"),
               graph=first,prior=sha("m24/e2e.json"),fastembed=sha(static.__file__),qdrant=sha(BINARY),
               server=client.info().version,client=version("qdrant-client"),python=platform.python_version(),
               platform=platform.platform(),panel=prior["panel"],params=params.model_dump(mode="json"),
               seed=SEED,cells=CELLS,receipt=sha(FILE.with_suffix(".npz")),metrics=metrics)
    rec["memory_script"] = sha("m24/local_audit.py")
    rec["memory"] = []
    for name in NAMES+NAMES[::-1]:
        report = subprocess.check_output([sys.executable,__file__,name],input=json.dumps(texts),text=True)
        rec["memory"].append(dict(name=name,**json.loads(report)))
        print(name,rec["memory"][-1],flush=True)
    validate(rec)
    with FILE.open("x") as f:
        json.dump(rec,f,indent=2,allow_nan=False)
    for k,v in metrics.items():
        print(k,np.round(v["ms"],4),round(v["queries_s"]),flush=True)


def validate(rec):
    if (rec["launcher"]!=sha(harness.__file__) or rec["quality"]!=sha("m24/u53.json") or rec["script"]!=sha(__file__)
        or rec["receipt"]!=sha(FILE.with_suffix(".npz")) or rec["cells"]!=[list(c) for c in CELLS]
        and rec["cells"]!=CELLS):
        raise ValueError("measurement")
    prev = json.loads(Path("m24/u49_speed.json").read_text())
    for k in ("graph","params","panel","fastembed","qdrant","seed","server","client"):
        if rec[k]!=prev[k]:
            raise ValueError(k)
    with np.load(FILE.with_suffix(".npz")) as f:
        raw = f["raw"]
        if raw.shape!=(4,12,512,3) or not (np.diff(raw,axis=-1)>0).all():
            raise ValueError("timer")
        for key,n in [("order",12),("indexes",512)]:
            if f[key].shape!=(4,n):
                raise ValueError(key)
            for seq in f[key]:
                np.testing.assert_array_equal(np.sort(seq),np.arange(n))
    for j,(model,n,k) in enumerate(CELLS):
        rec_m = rec["metrics"][f"{model}_{n}_{k}"]
        first,middle,last = raw[:,j].transpose(2,0,1)
        wall = last.max(1)-first.min(1)
        np.testing.assert_allclose(2048.e9/wall.sum(),rec_m["queries_s"],atol=1.e-9,rtol=0)
        np.testing.assert_allclose(512.e9/wall,rec_m["passes_qps"],atol=1.e-9,rtol=0)
        for field,delta in [("ms",last-first),("encode_ms",middle-first)]:
            np.testing.assert_allclose(np.quantile(delta,[.5,.95])/1.e6,rec_m[field],atol=1.e-10,rtol=0)
        np.testing.assert_allclose(np.quantile(last-first,[.5,.95],axis=1).T/1.e6,rec_m["passes_ms"],atol=1.e-10,rtol=0)
    print("verified",raw.size//3,"requests",flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["verify"]:
        validate(json.loads(FILE.read_text()))
    elif len(sys.argv)>1:
        name = sys.argv[1]
        if name!="v1":
            local_audit.ExperimentalZero = lambda:LegacyZero(name)
        local_audit.memory(name)
    else:
        harness.measure = measure
        harness.main()
