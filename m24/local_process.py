"""U29. Isolate the client processes for the four-lane, 100-result timing follow-up."""
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
from local_zero import ExperimentalZero,sha
from screen import TASKS,TextEmbedding,load_task
from universal import BASE,base
from compare import SEED
import native_search as native

DEST = Path("m24/u29_process.json")
LABELS = ("v1","local","replay")


def worker(name,port,grpc,texts,queue,ready,out):
    client = native.QdrantClient(host="127.0.0.1",port=port,grpc_port=grpc,prefer_grpc=True,timeout=30)
    try:
        params = native.m.SearchParams(hnsw_ef=256,quantization=native.m.QuantizationSearchParams(rescore=True,oversampling=4.))
        if name=="local":
            encode = ExperimentalZero().encode
        else:
            fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(BASE),local_files_only=True)
            encode = lambda text:next(fe.query_embed(text))
            cached = [encode(text) for text in texts]
        def one(i,replay):
            text = texts[i]
            begin = time.perf_counter_ns()
            v = cached[i] if replay else encode(text)
            mid = time.perf_counter_ns()
            r = client.query_points(native.NAME,query=v.tolist(),using="dense",limit=100,search_params=params,
                                    with_payload=False,with_vectors=False)
            hits = [(p.id,p.score) for p in r.points]
            end = time.perf_counter_ns()
            if len({i for i,s in hits})!=100 or not np.isfinite(v).all():
                raise ValueError("response")
            return begin,mid,end
        for j in range(16):
            one(j*32,False)
        out.put("ready")
        while True:
            item = queue.get(timeout=120)
            if item is None:
                break
            rep,k,lane,seq = item
            if name!=("v1" if k==2 else LABELS[k]):
                raise ValueError("worker identity")
            ready.wait(timeout=30)
            out.put((rep,k,lane,np.asarray([one(i,k==2) for i in seq],"i8")))
    finally:
        client.close()


def measure(client):
    if DEST.exists() or DEST.with_suffix(".npz").exists():
        raise FileExistsError(DEST)
    base()
    ref = json.loads(Path("m24/u29_speed.json").read_text())
    setup = native.snapshot(client)
    if (ref["graph"]!=setup or ref["qdrant"]!=sha(native.BINARY) or
        ref["quality"]!=sha("m24/u29.json") or ref["receipt"]!=sha("m24/u29_speed.npz")):
        raise ValueError("graph")
    texts = []
    for task in TASKS:
        q = load_task(task)[1]
        texts += [q[i] for i in np.random.default_rng(SEED).permutation(len(q))[:128]]
    if hashlib.sha256(json.dumps(texts).encode()).hexdigest()!=ref["panel"]:
        raise ValueError("panel")
    ctx = mp.get_context("spawn")
    processes = []
    seqs = []
    out = ctx.Queue()
    barrier = ctx.Barrier(4)
    settings = client.init_options
    rng = np.random.default_rng(SEED)
    order = np.array([[0,1,2],[1,0,2]]*3,"i4")
    indexes = np.array([rng.permutation(len(texts)) for _ in range(6)],"i4")
    a = np.zeros((6,3,len(texts),3),"i8")
    try:
        for name in ("v1","local"):
            for lane in range(4):
                queue = ctx.Queue()
                p = ctx.Process(target=worker,args=(name,settings["port"],settings["grpc_port"],texts,queue,barrier,out))
                p.start()
                processes.append(p)
                seqs.append(queue)
        for _ in processes:
            if out.get(timeout=40)!="ready":
                raise ValueError("warmup")
        for rep,cells in enumerate(order):
            for k in cells:
                for lane in range(4):
                    seqs[(4 if k==1 else 0)+lane].put((rep,k,lane,indexes[rep,lane::4]))
                seen = set()
                for i in range(4):
                    r,j,lane,raw = out.get(timeout=35)
                    if r!=rep or j!=k or lane in seen:
                        raise ValueError("block")
                    a[r,j,indexes[r,lane::4]] = raw
                    seen.add(lane)
                print(rep,LABELS[k],flush=True)
        for q in seqs:
            q.put(None)
        for p in processes:
            p.join(15)
            if p.exitcode!=0:
                raise RuntimeError("worker")
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join(5)
    if setup!=native.snapshot(client) or not (np.diff(a,axis=3)>0).all():
        raise ValueError("collection or clock")
    a -= a[:,:,:,0].min()
    metrics = {}
    for k,name in enumerate(LABELS):
        start,mid,end = a[:,k].transpose(2,0,1)
        duration = (end-start)/1.e6
        wall = (end.max(1)-start.min(1))/1.e9
        metrics[name] = dict(ms=np.percentile(duration,[50,95]).tolist(),qps=duration.size/wall.sum(),
                    passes_ms=np.percentile(duration,[50,95],axis=1).T.tolist(),passes_qps=(512/wall).tolist(),
                    encode_ms=np.percentile((mid-start)/1.e6,[50,95]).tolist())
        print(name,metrics[name]["ms"],metrics[name]["qps"],flush=True)
    with DEST.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,raw=a,indexes=indexes,order=order)
    with DEST.open("x") as f:
        json.dump(dict(label="Four independent processes per model. Replay bypasses only v1 encoding.",
             prior=sha("m24/u29_speed.json"),script=sha(__file__),launcher=sha("m24/native_search.py"),
             labels=LABELS,seed=SEED,metrics=metrics,receipt=sha(DEST.with_suffix(".npz"))),f,indent=2)


if __name__=="__main__":
    native.measure = measure
    native.main()
