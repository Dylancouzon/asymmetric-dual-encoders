"""D22. Breadth of mapped working set and the 32-term boundary. No transfer inputs."""
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import psutil
from qdrant_client import models as m
import native_timing as h
from fastzero_timing import loader,checked,sources,read,sha,save,KINDS
from public_words import tokenizer
from natural_input import inputs

ROOT = Path("m24")
FILE = ROOT/"d22.json"
SEED = 20261214
MODELS = KINDS[:3]
LENGTHS = (5,16,31,32,33,34,64,128,510)
COUNTS = (512,8192,131072)


def memory(kind):
    tok = tokenizer()
    job,rows = inputs()
    if job!=read(ROOT/"u56.json")["training"]["job"] or len(rows)!=COUNTS[-1]:
        raise ValueError("inventory")
    rnd = np.random.default_rng(SEED)
    seq = [rows[i] for i in rnd.permutation(len(rows))]
    texts = tok.decode_batch([v[1:-1] for v in seq],skip_special_tokens=False)
    for i in range(0,len(rows),4096):
        test = tok.encode_batch_fast(texts[i:i+4096])
        if [v.ids for v in test]!=seq[i:i+4096]:
            raise ValueError("round trip")
    panel = hashlib.sha256(json.dumps(texts).encode()).hexdigest()
    del test,seq,rows,tok
    process = psutil.Process()
    gc.collect()
    before = process.memory_full_info()
    fn = loader(kind)
    results = []
    digest = hashlib.sha256()
    for j,s in enumerate(texts,1):
        digest.update(fn(s))
        if j in COUNTS:
            gc.collect()
            now = process.memory_full_info()
            results.append([j,now.rss-before.rss,now.uss-before.uss])
    print(json.dumps(dict(kind=kind,panel=panel,vectors=digest.hexdigest(),growth=results)))


def make():
    tok = tokenizer()
    words = sorted(w for w,i in tok.get_vocab().items() if i>=999 and w.isascii() and w.isalpha() and len(w)>=3)
    rng = np.random.default_rng(SEED)
    panels = []
    for _ in range(128):
        r = rng.choice(len(words),size=510,replace=False)
        row = [words[i] for i in r]
        ids = [tok.token_to_id(w) for w in row]
        seq = [" ".join(row[:k]) for k in LENGTHS]
        if [t.ids for t in tok.encode_batch_fast(seq)]!=[[101,*ids[:k],102] for k in LENGTHS]:
            raise ValueError("synthetic token count")
        panels.extend(seq)
    return panels


def orders():
    rng = np.random.default_rng(SEED+1)
    return np.stack([rng.permutation(128*len(LENGTHS)) for _ in range(4)]),np.stack([
        rng.permutation(len(MODELS)) for _ in range(4)])


def measure(client):
    start = time.monotonic()
    prior = read(ROOT/"u57_speed.json")
    params = m.SearchParams(hnsw_ef=256,quantization=m.QuantizationSearchParams(rescore=True,oversampling=4.))
    if (h.snapshot(client)!=prior["graph"] or client.info().version!=prior["server"]
        or params.model_dump(mode="json")!=prior["params"] or sha(h.BINARY)!=prior["qdrant"]):
        raise ValueError("graph")
    panel = make()
    enc = [loader(k) for k in MODELS]
    from fastzero import LocalTextEmbedding
    native = LocalTextEmbedding().model._native
    for i,s in enumerate(panel):
        y,seg,_,_,base = native.encode(s,inspect=True)
        n = LENGTHS[i%len(LENGTHS)]
        if len(set(seg[1:-1]))!=n or n>32 and not np.array_equal(y,base):
            raise ValueError("boundary")
    def request(fn,s):
        now = time.perf_counter_ns
        first = now()
        v = fn(s)
        mid = now()
        response = client.query_points(h.NAME,query=v.tolist(),using="dense",limit=10,search_params=params,
                                       with_payload=False,with_vectors=False)
        hits = [(p.id,p.score) for p in response.points]
        end = now()
        if len({i for i,_ in hits})!=10 or not np.isfinite(v).all():
            raise ValueError("reply")
        return first,mid,end,v
    # Two complete prefixes warm each loader and the local graph.
    for fn in enc:
        for s in panel[:2*len(LENGTHS)]:
            request(fn,s)
    order,kinds = orders()
    a = np.empty((4,3,len(panel),3),"i8")
    vectors = np.empty((3,len(panel),1024),"f")
    for rep in range(4):
        for k in kinds[rep]:
            block = np.empty_like(vectors[k])
            for i in order[rep]:
                *times,y = request(enc[k],panel[i])
                a[rep,k,i] = times
                block[i] = y
            if not rep:
                vectors[k] = block
            else:
                np.testing.assert_array_equal(block.view("u4"),vectors[k].view("u4"))
            print("pass",rep,MODELS[k],time.monotonic()-start,flush=True)
    np.testing.assert_array_equal(vectors[0],vectors[1])
    if h.snapshot(client)!=prior["graph"] or time.monotonic()-start>600:
        raise ValueError("service or cap")
    a -= a[:,:,:,0].min()
    y = vectors.reshape(3,128,len(LENGTHS),1024)[:,:,2:6].astype("d")
    y /= np.linalg.norm(y,axis=-1,keepdims=True)
    shifts = 1-(y[:,:,:-1]*y[:,:,1:]).sum(-1)
    with FILE.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,times=a,order=order,kinds=kinds,shifts=shifts)


def replay(meta):
    if (meta["script"]!=sha(__file__) or meta["helper"]!=sha("m24/fastzero_timing.py")
        or meta["graph"]!=sha("m24/u57_speed.json") or meta["adapter"]!=sha("m24/d19.json")
        or meta["timings"]!=sha(FILE.with_suffix(".npz")) or meta["seed"]!=SEED):
        raise ValueError("receipt")
    growth = {k:[] for k in MODELS}
    digests = {}
    rng = np.random.default_rng(SEED+2)
    for k,r in zip(np.concatenate([rng.permutation(MODELS) for _ in range(3)]),meta["memory"],strict=True):
        key = k if k=="adapter" else "v1"
        if (r["kind"]!=k or digests.setdefault(key,r["vectors"])!=r["vectors"]
            or digests.setdefault("texts",r["panel"])!=r["panel"] or tuple(v[0] for v in r["growth"])!=COUNTS):
            raise ValueError("memory replay")
        growth[k].append(r["growth"])
    with np.load(FILE.with_suffix(".npz")) as f:
        a = f["times"]
        if a.shape!=(4,3,128*len(LENGTHS),3) or np.any(np.diff(a,axis=-1)<=0):
            raise ValueError("timing")
        for k,v in zip(("order","kinds"),orders()):
            np.testing.assert_array_equal(f[k],v)
        shifts = f["shifts"]
    out = {}
    for j,k in enumerate(MODELS):
        x,y,z = a[:,j].reshape(4,128,len(LENGTHS),3).transpose(3,0,1,2)
        out[k] = dict(rss_uss_MB=(np.median(growth[k],axis=0)[:,1:]/1.e6).tolist(),
                      discontinuity=np.percentile(shifts[j],[50,95],axis=0).T.tolist(),
                      encode_ms=(np.percentile(y-x,[50,95],axis=(0,1)).T/1.e6).tolist(),
                      overall_ms=(np.percentile(z-x,[50,95],axis=(0,1)).T/1.e6).tolist())
        print(k,np.round(out[k]["rss_uss_MB"],1),np.round(out[k]["discontinuity"],4),
              np.round(out[k]["overall_ms"],4),flush=True)
    return out


def run():
    if FILE.exists() or FILE.with_suffix(".npz").exists():
        raise FileExistsError(FILE)
    parity = read(ROOT/"d19.json")
    if checked()!=parity["conversion"] or sources()!=parity["scripts"]:
        raise ValueError("assets")
    start = time.monotonic()
    rng = np.random.default_rng(SEED+2)
    memory_rows = []
    for i in range(3):
        for k in rng.permutation(MODELS):
            result = subprocess.check_output([sys.executable,__file__,k],text=True)
            memory_rows.append(json.loads(result))
            print("memory",i,k,time.monotonic()-start,flush=True)
            if time.monotonic()-start>600:
                raise RuntimeError("cap")
    h.measure = measure
    h.main()
    meta = dict(script=sha(__file__),helper=sha("m24/fastzero_timing.py"),graph=sha("m24/u57_speed.json"),
                adapter=sha("m24/d19.json"),seed=SEED,timings=sha(FILE.with_suffix(".npz")),memory=memory_rows,
                samples=list(COUNTS),lengths=list(LENGTHS),seconds=time.monotonic()-start)
    meta["results"] = replay(meta)
    save(FILE,meta)


if __name__=="__main__":
    if sys.argv[1:] == ["verify"]:
        r = read(FILE)
        if replay(r)!=r["results"]:
            raise ValueError("summary")
    elif sys.argv[1:] and sys.argv[1] in MODELS:
        memory(sys.argv[1])
    else:
        run()
