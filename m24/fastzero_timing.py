"""D19. Reuse U57's local Qdrant settings and panel. API, startup and memory costs."""
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from importlib.metadata import version

import numpy as np
import psutil
from qdrant_client import models as m
import native_timing as h
from fastzero import LocalTextEmbedding,TermZero,sha
from fastzero_test import control,checked,read,save,sources

FILE = Path("m24/d19_speed.json")
KINDS = ("v1","mapped_v1","adapter","terms2")
CELLS = list(itertools.product(KINDS[:3],(1,4),(10,100)))
h.CELLS = CELLS


def loader(k):
    if k=="terms2":
        return TermZero(k).encode
    if k not in KINDS:
        raise ValueError("model")
    model = LocalTextEmbedding() if k=="adapter" else control(k=="mapped_v1")
    return lambda s:next(model.query_embed(s))


def memory(k):
    texts = json.load(sys.stdin)
    p = psutil.Process()
    gc.collect()
    before = p.memory_full_info()
    now = time.perf_counter_ns
    start = now()
    fn = loader(k)
    y = fn(texts[0])
    first = now()-start
    if y.shape!=(1024,):
        raise ValueError("output")
    for s in texts:
        fn(s)
    times = []
    digest = hashlib.sha256()
    for s in texts:
        a = now()
        vec = fn(s)
        times.append(now()-a)
        digest.update(vec)
    gc.collect()
    after = p.memory_full_info()
    print(json.dumps(dict(k=k,first_ns=first,encode_ns=times,vectors=digest.hexdigest(),
                          rss=after.rss-before.rss,uss=after.uss-before.uss)))


def panel():
    prior = read(Path("m24/u57_speed.json"))
    parity = read(Path("m24/d19.json"))
    if (checked()!=parity["conversion"] or sources()!=parity["scripts"]
        or prior["receipt"]!=sha("m24/u57_speed.npz") or sha(h.BINARY)!=prior["qdrant"]):
        raise ValueError("provenance")
    texts = []
    for task in h.TASKS:
        q = h.load_task(task)[1]
        texts.extend(q[i] for i in np.random.default_rng(h.SEED).permutation(len(q))[:128])
    if prior["panel"]!=hashlib.sha256(json.dumps(texts).encode()).hexdigest():
        raise ValueError("panel")
    return texts,prior


def samples(client):
    texts = st["texts"]
    first = h.snapshot(client)
    prev = st["prior"]
    params = m.SearchParams(hnsw_ef=256,quantization=m.QuantizationSearchParams(rescore=True,oversampling=4.))
    if (first!=prev["graph"] or first["status"]!="green" or prev["params"]!=params.model_dump(mode="json")
        or prev["server"]!=client.info().version or prev["client"]!=version("qdrant-client")):
        raise ValueError("service")
    enc = {k:loader(k) for k in KINDS[:3]}
    for s in texts:
        np.testing.assert_array_equal(enc["v1"](s),enc["mapped_v1"](s))
    def one(fn,k,text):
        start = time.perf_counter_ns()
        v = fn(text)
        mid = time.perf_counter_ns()
        reply = client.query_points(h.NAME,query=v.tolist(),using="dense",limit=k,search_params=params,
                                    with_payload=False,with_vectors=False)
        hits = [(p.id,p.score) for p in reply.points]
        end = time.perf_counter_ns()
        if len({i for i,_ in hits})!=k or not np.isfinite(v).all():
            raise ValueError("response")
        return start,mid,end
    for fn in enc.values():
        for k in (10,100):
            for text in texts[::32]:
                one(fn,k,text)
    rng = np.random.default_rng(h.SEED)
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
                jobs = [executor.submit(lane,sync,a[rep,j],indexes[rep,i::n],enc[name],k) for i in range(n)]
                for job in jobs:
                    job.result()
                print("finished",rep,CELLS[j],flush=True)
    if h.snapshot(client)!=first:
        raise ValueError("changed graph")
    a -= a[:,:,:,0].min()
    with FILE.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,raw=a,order=order,indexes=indexes)
    st["metrics"] = h.stats(a)


def verify(rec):
    prev = read(Path("m24/u57_speed.json"))
    if (rec["launcher"]!=sha(h.__file__) or rec["script"]!=sha(__file__) or rec["prior"]!=sha("m24/u57_speed.json")
        or rec["parity"]!=sha("m24/d19.json") or sha(FILE.with_suffix(".npz"))!=rec["raw"]
        or rec["cells"]!=[list(c) for c in CELLS] or rec["panel"]!=prev["panel"] or rec["seed"]!=h.SEED):
        raise ValueError("identity")
    orders = np.random.default_rng(h.SEED+19)
    vectors = {}
    if len(rec["memory"])!=12:
        raise ValueError("memory passes")
    for j in range(3):
        expected = orders.permutation(KINDS).tolist()
        for k,u in zip(expected,rec["memory"][j*4:j*4+4],strict=True):
            key = "v1" if k in KINDS[:2] else "u57"
            if (u["k"]!=k or len(u["encode_ns"])!=512 or min(u["encode_ns"])<=0 or u["first_ns"]<=0
                or vectors.setdefault(key,u["vectors"])!=u["vectors"]):
                raise ValueError("memory")
    for k in KINDS:
        rows = [u for u in rec["memory"] if u["k"]==k]
        print(k,"median first ms, RSS MB, USS MB, warm microseconds",np.median(
            [[u["first_ns"]/1.e6,u["rss"]/1.e6,u["uss"]/1.e6,np.median(u["encode_ns"])/1.e3] for u in rows],axis=0))
    with np.load(FILE.with_suffix(".npz")) as f,np.load("m24/u57_speed.npz") as ref:
        for key in ("order","indexes"):
            np.testing.assert_array_equal(f[key],ref[key])
        a = f["raw"]
        if a.shape!=(4,12,512,3) or (np.diff(a,axis=3)<=0).any():
            raise ValueError("timer")
    for j,(name,n,k) in enumerate(CELLS):
        entry = rec["metrics"][f"{name}_{n}_{k}"]
        start,mid,end = a[:,j].transpose(2,0,1)
        wall = end.max(1)-start.min(1)
        np.testing.assert_allclose(2048.e9/wall.sum(),entry["queries_s"],rtol=0,atol=1.e-9)
        np.testing.assert_allclose(512.e9/wall,entry["passes_qps"],rtol=0,atol=1.e-9)
        for field,delta in (("ms",end-start),("encode_ms",mid-start)):
            np.testing.assert_allclose(np.quantile(delta,[.5,.95])/1.e6,entry[field],rtol=0,atol=1.e-10)
        np.testing.assert_allclose(np.quantile(end-start,[.5,.95],axis=1).T/1.e6,entry["passes_ms"],rtol=0,atol=1.e-10)
        print(name,n,k,np.round(entry["ms"],4),"worst pass",np.round(np.max(entry["passes_ms"],axis=0),4))
    print("verified",a.size//3,"requests")


st = {}
if __name__=="__main__":
    if sys.argv[1:]==["verify"]:
        verify(read(FILE))
    elif len(sys.argv)>1:
        memory(sys.argv[1])
    else:
        start = time.monotonic()
        if FILE.exists() or FILE.with_suffix(".npz").exists():
            raise FileExistsError(FILE)
        st["texts"],st["prior"] = panel()
        reports = []
        rng = np.random.default_rng(h.SEED+19)
        for j in range(3):
            for k in rng.permutation(KINDS).tolist():
                b = subprocess.check_output([sys.executable,__file__,k],input=json.dumps(st["texts"]),text=True)
                reports.append(json.loads(b))
                print("memory",j,k,time.monotonic()-start,flush=True)
        h.measure = samples
        h.main()
        rec = dict(launcher=sha(h.__file__),script=sha(__file__),prior=sha("m24/u57_speed.json"),parity=sha("m24/d19.json"),
                   panel=st["prior"]["panel"],raw=sha(FILE.with_suffix(".npz")),cells=list(map(list,CELLS)),seed=h.SEED,
                   memory=reports,metrics=st["metrics"],seconds=time.monotonic()-start)
        verify(rec)
        save(FILE,rec)
