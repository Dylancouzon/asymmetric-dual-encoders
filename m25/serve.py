"""Stock loopback search against one disposable copy of the E16 graph."""
import concurrent.futures as futures
import contextlib
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

import numpy as np
import psutil
from qdrant_client import QdrantClient, models as qm
from nano import ROOT,HUB,BASE,CPU,NAME,read,save,sha,digest,norm,TextEmbedding
from providers import source,CORE

COLLECTION = "e16-fiqa-fixed-binary"
PARAM = qm.SearchParams(hnsw_ef=256,quantization=qm.QuantizationSearchParams(rescore=True,oversampling=4.0))
EXACT = qm.SearchParams(exact=True,quantization=qm.QuantizationSearchParams(ignore=True))
BGE = HUB/"models--qdrant--bge-small-en-v1.5-onnx-q/snapshots/aa8f8b060edb00e03bfdd08813a2949946c8ba55"


def corpus():
    import pyarrow.parquet as pq
    path = Path(os.environ["M15_INPUT"])/"hub_vectors/fiqa"
    ids = path/"doc_ids.json"
    vec = path/"doc_vecs.npy"
    src = HUB/"datasets--BeIR--fiqa/snapshots/979c07a7cb5ccc6ca009792241fa1250b98055dd/corpus/corpus-00000-of-00001.parquet"
    assert sha(src)=="b36bb07dab3bfad488190818828e749a52faf5ba391c1d51dac8b06064576f99"
    assert sha(ids)=="9edadfd39a8a05da1789d2e1172878d2714177c2a86eb8d091f54d98eb334857"
    assert sha(vec)=="9e9cbaa0c7f8df7bf01cddea3d519289305e81ba4373de8c548d7d5dba4c7830"
    table = pq.read_table(src).to_pylist()
    assert [str(r["_id"]) for r in table]==read(ids)
    text = [f"{(r.get('title') or '').strip()} {(r['text'] or '').strip()}".strip() for r in table]
    formatted = hashlib.sha256(json.dumps(text).encode()).hexdigest()
    assert formatted=="ad73601b3132ea1338276b0313d95401878592e2aecb49f1c84a0f5bdd8c5759"
    a = np.load(vec,mmap_mode="r")
    assert a.shape==(57638,1024) and a.dtype==np.float16
    return a,dict(ids=sha(ids),vectors=sha(vec),source=sha(src),texts=formatted)


def panel():
    sys.path.insert(0,"m24")
    import prepare
    rng = np.random.default_rng(2500)
    items = []
    for task in ("squad","esci"):
        _,strings,_,_,note = prepare.dataset(task)
        meta = read("m25/screen.json")["tasks"][task]["baseline"]["inputs"]["inputs"]
        assert all(meta[k]==v for k,v in note.items())
        items.extend(rng.choice(strings,64,replace=False).tolist())
    rng.shuffle(items)
    save(ROOT/"panel.json",items)


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        return sock.getsockname()[1]


def connect(http,grpc):
    return QdrantClient(host="127.0.0.1",port=http,grpc_port=grpc,prefer_grpc=True,timeout=15)


def snapshot(c):
    info = c.get_collection(COLLECTION)
    assert info.status.value=="green" and info.indexed_vectors_count==info.points_count==57638
    cfg = info.config.model_dump(mode="json")
    assert cfg["params"]["vectors"]["dense"]["size"]==1024 and cfg["params"]["vectors"]["dense"]["distance"]=="Cosine"
    assert "binary" in cfg["quantization_config"]
    return dict(config=cfg,points=info.points_count,status=info.status.value,version=c.info().version)


@contextlib.contextmanager
def server():
    root = Path(os.environ["M15_INPUT"])
    binary = root/"qdrant/qdrant"
    assert sha(binary)==read("m24/native_search.json")["qdrant"]
    a,identity = corpus()
    with tempfile.TemporaryDirectory(dir=ROOT.resolve()) as name:
        temp = Path(name)
        shutil.copytree(root/"e16-quantization-pilot/storage",temp/"storage")
        http,grpc = port(),port()
        assert http!=grpc
        env = dict(os.environ,QDRANT__STORAGE__STORAGE_PATH=str(temp/"storage"),
                   QDRANT__TELEMETRY_DISABLED="true",QDRANT__SERVICE__HOST="127.0.0.1",
                   QDRANT__SERVICE__HTTP_PORT=str(http),QDRANT__SERVICE__GRPC_PORT=str(grpc))
        with (temp/"server.log").open("w") as log:
            proc = subprocess.Popen([str(binary)],cwd=temp,env=env,stdout=log,stderr=log)
        try:
            for _ in range(100):
                try:
                    with urlopen(f"http://127.0.0.1:{http}/readyz",timeout=1):
                        break
                except OSError:
                    time.sleep(.2)
            else:
                raise RuntimeError((temp/"server.log").read_text()[-800:])
            c = connect(http,grpc)
            try:
                before = snapshot(c)
                ids = [0,1,512,2048,30000,57637]
                points = c.retrieve(COLLECTION,ids=ids,with_vectors=True,with_payload=False)
                assert sorted(pt.id for pt in points)==ids
                for pt in points:
                    np.testing.assert_allclose(pt.vector["dense"],norm(a[pt.id].astype(np.float32)),atol=1e-5)
                info = dict(graph=before,source=identity,binary=sha(binary),params=PARAM.model_dump(mode="json"))
                yield http,grpc,info,psutil.Process(proc.pid)
                assert before==snapshot(c)
            finally:
                c.close()
        finally:
            proc.terminate()
            proc.wait(timeout=15)


def search(c,q,params):
    result = c.query_points(COLLECTION,query=q.tolist(),using="dense",limit=10,search_params=params,
                            with_vectors=False,with_payload=False)
    hits = [p.id for p in result.points]
    assert len(set(hits))==10
    return hits


def percentiles(samples):
    return np.percentile(samples,[50,95]).tolist()


def worker(build,tag,provider,http,grpc,repeat,n,out):
    rev = source(build)
    texts = read(ROOT/"panel.json")[:n]
    path = BGE if tag=="bge" else ROOT/tag
    name = "BAAI/bge-small-en-v1.5" if tag=="bge" else NAME
    rows = [f for f in path.iterdir() if f.is_file()]
    kw = dict(coreml_lengths=[64]) if build=="main" and provider==CORE else {}
    process = psutil.Process()
    rss = lambda:process.memory_info().rss
    start_mem = rss()
    pre = resource.getrusage(resource.RUSAGE_SELF)
    clock = time.perf_counter_ns
    start = clock()
    m = TextEmbedding(name,specific_model_path=str(path.resolve()),providers=[provider],threads=4,
                      local_files_only=True,cache_dir=str((ROOT/f"cache-{build}-{tag}-{provider}").resolve()),**kw)
    load = clock()
    loaded = rss()
    encode = lambda text:next(m.query_embed(text))
    first = encode(texts[0])
    finish = clock()
    post = resource.getrusage(resource.RUSAGE_SELF)
    assert first.dtype==np.float32 and first.shape==((384,) if tag=="bge" else (1024,))
    report = dict(revision=rev,model=tag,provider=provider,repeat=repeat,n=n,bytes=sum(f.stat().st_size for f in rows),
                  process_baseline=start_mem,loaded_rss=loaded,added=loaded-start_mem,
                  load_ms=(load-start)/1e6,first_ms=(finish-load)/1e6,
                  faults=[post.ru_minflt-pre.ru_minflt,post.ru_majflt-pre.ru_majflt],reads=post.ru_inblock-pre.ru_inblock,
                  panel=digest(texts),lengths=np.percentile([len(m.model.tokenizer.encode(s).ids) for s in texts],[0,50,95,100]).tolist())
    for s in texts[:8]:
        encode(s)
    token = []
    for s in texts:
        a = clock()
        m.model.tokenizer.encode(s)
        token.append((clock()-a)/1e6)
    report["token_ms"]=percentiles(token)
    rng = np.random.default_rng(251212+repeat)
    seq = rng.permutation(n)
    batch_ms = []
    if provider==CPU or build=="main":
        for j in range(16):
            batch = [texts[i] for i in rng.choice(n,16)]
            a = clock()
            q = list(m.query_embed(batch,batch_size=16))
            batch_ms.append((clock()-a)/1e6)
            assert len(q)==16
        report["batch16_ms"]=percentiles(batch_ms)
    if tag=="bge":
        values = []
        for i in seq:
            a = clock()
            encode(texts[i])
            values.append((clock()-a)/1e6)
        report["encode_ms"]=percentiles(values)
    else:
        clients = [connect(http,grpc) for _ in range(4)]
        try:
            for c in clients:
                search(c,first,PARAM)
            for count in (1,4):
                def stream(k):
                    rows = []
                    for idx in seq[k::count]:
                        a = clock()
                        q = encode(texts[idx])
                        b = clock()
                        search(clients[k],q,PARAM)
                        end = clock()
                        rows.append([(b-a)/1e6,(end-a)/1e6])
                    return rows
                with futures.ThreadPoolExecutor(count) as pool:
                    a = clock()
                    raw = np.vstack(list(pool.map(stream,range(count))))
                    wall = (clock()-a)/1e9
                assert len(raw)==n
                report[count]=dict(encode_ms=percentiles(raw[:,0]),total_ms=percentiles(raw[:,1]),qps=n/wall)
            recall = []
            for text in texts[:16]:
                q = encode(text)
                recall.append(len(set(search(clients[0],q,PARAM))&set(search(clients[0],q,EXACT)))/10)
            report["ann_overlap"]=float(np.mean(recall))
        finally:
            for c in clients:
                c.close()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report.update(total_rss=rss(),peak=peak,incremental_peak=peak-start_mem,
                  cold_first_vector_ms=(finish-start)/1e6)
    save(out,report)


def run(label):
    smoke = label.startswith("smoke")
    path = ROOT/label
    path.mkdir()
    if (ROOT/"panel.json").exists():
        (ROOT/"panel.json").rename(path/"previous-panel.json")
    panel()
    artifacts = {}
    for tag,directory in [("nano",BASE),("layer4",ROOT/"layer4"),("bge",BGE)]:
        files = {f.name:sha(f) for f in sorted(directory.iterdir()) if f.is_file()}
        if tag=="bge":
            assert files["model_optimized.onnx"]=="51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431"
        else:
            expected = read("m25/baseline.json")["files"]
            if tag=="layer4":
                expected["model.onnx"]=read("m25/extra.json")["inputs"]["exports"]["4"]
            assert files==expected
        artifacts[tag]=files
    arms = [(b,m,p) for b in ("release","main") for m in ("nano","layer4") for p in (CPU,CORE)]
    arms.extend((b,"bge",CPU) for b in ("release","main"))
    rng = np.random.default_rng(251212)
    results = []
    with server() as (http,grpc,meta,proc):
        meta.update(artifacts=artifacts,bge_revision=BGE.name,cache="fresh process, OS and compiled caches retained")
        print("ready",meta["graph"]["version"],flush=True)
        for r in range(1 if smoke else 3):
            for i in rng.permutation(len(arms)):
                b,m,p = arms[i]
                out = path/f"{r}-{i}.json"
                env = dict(os.environ,PYTHONPATH=str((ROOT/"main").resolve()) if b=="main" else "")
                with out.with_suffix(".log").open("w") as log:
                    args = [sys.executable,__file__,"worker",b,m,p,http,grpc,r,16 if smoke else 128,out]
                    task = subprocess.run(list(map(str,args)),env=env,stdout=log,stderr=log,timeout=60)
                print(r,i,b,m,p,task.returncode,flush=True)
                if task.returncode:
                    raise RuntimeError(out.with_suffix(".log").read_text()[-1000:])
                result = read(out)
                result["server_rss"]=proc.memory_info().rss
                results.append(result)
        meta["server_rss"]=proc.memory_info().rss
    save(path/"report.json",dict(source=sha(__file__),seed=251212,host="M5 Pro",metadata=meta,runs=results))


if __name__=="__main__":
    if sys.argv[1]=="worker":
        worker(*sys.argv[2:5],*map(int,sys.argv[5:9]),sys.argv[9])
    else:
        run(sys.argv[1])
