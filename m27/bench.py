"""One B4-style warm local timing screen, one packed candidate against V1."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

import numpy as np
import psutil

SEED = 20261213
SIZES = {"normal":512, "long":204}
ROOT = Path("work/m27")
CANDIDATES = ("lite","hybrid","small","codes","tiny","joint","add","lean","plus")


def cells(kind):
    if kind not in CANDIDATES:
        raise ValueError("candidate")
    return list(itertools.product(("v1",kind),(1,4),(10,100)))


def timing_file(folder, name):
    if (folder.resolve().parent != ROOT.resolve() or not folder.name.startswith("bench_")
            or name not in SIZES):
        raise ValueError("unsafe timing destination")
    path = folder/(name+".npz")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    return path


def millis(x):
    return (np.quantile(x,[.5,.95])/1.e6).tolist()


def replay(data,kind,n):
    raw = data["raw"]
    if (raw.shape!=(4,8,n,3) or raw.dtype!=np.int64 or np.any(np.diff(raw,axis=-1)<=0)
            or data["order"].shape!=(4,8) or data["indexes"].shape!=(4,n)):
        raise ValueError("timing shape")
    rng = np.random.default_rng(SEED)
    for order,index in zip(data["order"],data["indexes"],strict=True):
        np.testing.assert_array_equal(order,rng.permutation(8))
        np.testing.assert_array_equal(index,rng.permutation(n))
    metrics = {}
    for j,(model,clients,hits) in enumerate(cells(kind)):
        a,b,c = raw[:,j].transpose(2,0,1)
        r = metrics.setdefault(f"{clients}_{hits}",{})
        r[model] = dict(request_ms=millis(c-a),encode_ms=millis(b-a))
        if model==kind:
            r["request_change_pct"] = (100*(np.array(r[kind]["request_ms"])/r["v1"]["request_ms"]-1)).tolist()
    return metrics


def idle(folder,stage):
    probe = [psutil.cpu_times_percent(interval=1).idle for _ in range(5)]
    with (folder/"idle.jsonl").open("a") as f:
        f.write(json.dumps([time.time_ns(),stage,probe])+"\n")
    print(stage,probe,flush=True)
    if np.median(probe)<85:
        raise RuntimeError("idle gate failed, leave artifacts and retry later")
    return probe


def launch(folder,stage,kind,payload,deadline):
    timeout = min(90,deadline-time.monotonic())
    if timeout<5:
        raise TimeoutError("insufficient timing window")
    cmd = [sys.executable,"-Bu",__file__,stage,kind,str(folder)]
    proc = subprocess.Popen(cmd,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                            start_new_session=True)
    try:
        out,_ = proc.communicate(payload,timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid,signal.SIGTERM)
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
        raise
    if proc.returncode:
        raise RuntimeError((stage,kind,proc.returncode))
    return out


def loader(kind):
    if kind in ("v1","mapped_v1"):
        from wide_cost import original_loader
        return original_loader(kind)
    if kind not in CANDIDATES:
        raise ValueError("model")
    from packed import Query
    obj = Query(kind)
    return lambda text:next(obj.query_embed(text))


def memory(kind):
    import packed
    from row_cache import snap
    import wide_cost
    normal,tasks,long = json.load(sys.stdin)
    def snapshot():
        return snap() | {"peak":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    base = snapshot()
    clock = time.perf_counter_ns
    start = clock()
    fn = loader(kind)
    create = clock()-start
    first = fn(normal[0])
    startup = clock()-start
    loaded = snapshot()
    def stream(texts):
        digest = hashlib.sha256()
        times = []
        before = snapshot()
        for s in texts:
            t = clock()
            v = fn(s)
            times.append(clock()-t)
            if v.shape!=(1024,) or v.dtype!=np.float32:
                raise ValueError("vector")
            digest.update(v)
        return dict(ns=times,digest=digest.hexdigest(),before=before,after=snapshot())
    first_pass = stream(normal)
    repeat = stream(normal)
    full = {k:stream(v) for k,v in tasks.items()}
    np.testing.assert_array_equal(first,fn(normal[0]))
    # Verify the actual long inputs too, outside the B4 measurement window.
    long_hashes = {}
    for name,seq in long.items():
        h = hashlib.sha256()
        for text in seq:
            v = fn(text)
            if v.shape!=(1024,) or v.dtype!=np.float32:
                raise ValueError("long vector")
            h.update(v)
        long_hashes[name] = h.hexdigest()
    print(json.dumps(dict(base=base,create_ns=create,start_ns=startup,loaded=loaded,
                          first=first_pass,repeat=repeat,tasks=full,long=long_hashes),allow_nan=False))


def trial(kind,folder):
    cells(kind)
    for panel in SIZES:
        timing_file(folder,panel)
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("private trial folder")
    from b4_cost import checked_panels,t
    panels,prior = checked_panels()
    t.loader = loader
    t.KINDS = ("v1","mapped_v1",kind)
    t.h.CELLS = t.CELLS = cells(kind)
    t.h.SEED = SEED
    def measure(client):
        for panel,texts in panels.items():
            t.FILE = timing_file(folder,panel)
            t.st.update(texts=texts,prior=prior)
            t.samples(client)
    t.h.measure = measure
    t.h.main()


def memory_summary(record,kind,quality):
    if (record["first"]["digest"]!=record["repeat"]["digest"]
            or not 0<record["create_ns"]<=record["start_ns"]):
        raise ValueError("startup or repeat")
    streams = record["tasks"]
    if set(record["long"])!={"economics","psychology"} or any(
            quality["tasks"][name]["outputs"][kind]!=digest for name,digest in record["long"].items()):
        raise ValueError(("long quality digest",kind))
    for name,entry in streams.items():
        ref = quality["tasks"][name]
        if entry["digest"]!=ref["outputs"][kind] or len(entry["ns"])!=ref["n"]:
            raise ValueError(("quality digest",name,kind))
    base = record["base"]
    end = list(streams.values())[-1]["after"]
    stages = dict(first=record["first"]["ns"],repeat=record["repeat"]["ns"],
                  development=[v for row in streams.values() for v in row["ns"]])
    if any(len(stages[k])!=n or min(stages[k])<=0 for k,n in
           (("first",512),("repeat",512),("development",13509))):
        raise ValueError("encoding times")
    return dict(startup_ms=record["start_ns"]/1.e6,create_ms=record["create_ns"]/1.e6,
                encode_ms={k:millis(v) for k,v in stages.items()},
                base=base,loaded=record["loaded"],first=record["first"]["after"],
                repeat=record["repeat"]["after"],end=end,
                added_rss=end["rss"]-base["rss"],added_footprint=end["footprint"]-base["footprint"],
                startup_read=record["loaded"]["read"]-base["read"],
                stream_read=end["read"]-record["first"]["before"]["read"])


def inventory(kind):
    from public_words import BASE, MODELS, sha
    package = ROOT/"packed"
    files = {"v1":[BASE/k for k in MODELS],kind:[package/f for f in (
        kind+".bin","tokenizer.json","encoder.dylib","manifest.json")]}
    result = {}
    for name,paths in files.items():
        entries = {p.name:dict(bytes=p.stat().st_size,sha=sha(p)) for p in paths}
        if name=="v1" and {k:v["sha"] for k,v in entries.items()}!=MODELS:
            raise ValueError("V1 files")
        result[name] = dict(files=entries,bytes=sum(r["bytes"] for r in entries.values()))
    return result


def run(kind, diagnostic=None):
    deadline = time.monotonic()+155
    roster = cells(kind)
    destination = Path("m27")/(f"ambient_{kind}.json" if diagnostic else f"bench_{kind}.json")
    if destination.exists():
        raise FileExistsError(destination)
    from b4_cost import checked_panels,t,old
    from public_words import read,save,sha
    from dev import PIN
    from packed import KINDS
    import fastembed
    if kind not in KINDS:
        raise ValueError("unavailable in this packed build: "+kind)
    fe = ROOT/"fastembed-main"
    qpath = Path("m27/packed.json")
    quality = read(qpath)
    if (quality["pin"]!=PIN or not Path(fastembed.__file__).resolve().is_relative_to(fe.resolve())
            or subprocess.check_output(["git","-C",str(fe),"rev-parse","HEAD"],text=True).strip()!=PIN
            or subprocess.check_output(["git","-C",str(fe),"status","--porcelain"])):
        raise ValueError("FastEmbed mismatch")
    panels,prior = checked_panels()
    texts = {k:list(t.h.load_task(k)[1]) for k in t.h.TASKS}
    if sum(map(len,texts.values()))!=13509:
        raise ValueError("stream")
    for name,seq in texts.items():
        ref = quality["tasks"][name]
        if ref["n"]!=len(seq) or not ref["outputs"][kind]:
            raise ValueError("quality task")
    folder = ROOT/f"bench_{kind}_{time.time_ns()}"
    folder.mkdir(mode=0o700)
    print("raw timing folder",folder,flush=True)
    sources = [Path(__file__),Path("m27/packed.py"),qpath]+[Path("m24")/n for n in
        ("b4_cost.py","row_cache.py","compact_check.py","wide_cost.py","fastzero_timing.py","native_timing.py")]
    def provenance():
        return {p.name:sha(p) for p in sources}
    rec = dict(label="One warm screen. No relevance or cold-disk claims.",pin=PIN,seed=SEED,
               folder=str(folder),sources=provenance(),assets=inventory(kind),cells=roster,
               panel={k:old.docs.digest(v) for k,v in panels.items()},
               service={k:prior[k] for k in ("graph","params","client","server","qdrant")},
               memory={},idle={},metrics={},raw={})
    if diagnostic:
        rec.update(label="Exploratory under background load. No idle or cold-read claim.",ambient=diagnostic)
    long = {}
    offset = 0
    for name in old.docs.PINS:
        n = quality["tasks"][name]["n"]
        long[name] = panels["long"][offset:offset+n]
        offset += n
    if offset!=SIZES["long"]:
        raise ValueError("long partitions")
    payload = json.dumps([panels["normal"],texts,long])
    for name in ("v1",kind):
        rec["idle"][name] = idle(folder,name)
        record = json.loads(launch(folder,"memory",name,payload,deadline))
        path = folder/(name+".json")
        save(path,record)
        rec["raw"][path.name] = sha(path)
        rec["memory"][name] = memory_summary(record,name,quality)
        print(name,rec["memory"][name]["encode_ms"],flush=True)
    mem = rec["memory"]
    rec["extra_rss_bytes"] = mem[kind]["added_rss"]-mem["v1"]["added_rss"]
    rec["idle"]["service"] = idle(folder,"service")
    launch(folder,"trial",kind,"",deadline)
    for panel,n in SIZES.items():
        path = folder/(panel+".npz")
        with np.load(path,allow_pickle=False) as data:
            rec["metrics"][panel] = replay(data,kind,n)
        rec["raw"][path.name] = sha(path)
    if provenance()!=rec["sources"] or inventory(kind)!=rec["assets"]:
        raise ValueError("assets changed")
    save(destination,rec)
    print(destination,rec["metrics"])


def synthetic():
    n = 7
    rng = np.random.default_rng(SEED)
    orders,queries = zip(*[(rng.permutation(8),rng.permutation(n)) for _ in range(4)])
    raw = np.broadcast_to(np.array([0,500000,1000000],"i8"),(4,8,n,3)).copy()
    raw[:,4:,:,2] += 250000
    fake = dict(raw=raw,order=np.stack(orders),indexes=np.stack(queries))
    for kind in CANDIDATES:
        result = replay(fake,kind,n)
        assert len(result)==4
        assert all(r["request_change_pct"]==[25.,25.] for r in result.values())
    def reject(fn):
        try:
            fn()
        except (AssertionError,ValueError):
            return
        raise RuntimeError("expected rejection")
    reject(lambda:timing_file(Path("m24"),"normal"))
    reject(lambda:cells("../lite"))
    raw[0,0,0,1] = 0
    reject(lambda:replay(fake,"lite",n))
    raw[0,0,0,1] = 500000
    fake["order"][0] = fake["order"][0,::-1]
    reject(lambda:replay(fake,"lite",n))
    ss = dict(rss=5,footprint=7,read=9)
    seq = dict(ns=[1]*512,digest="ok",before=ss,after=ss)
    record = dict(first=seq,repeat=seq,create_ns=2,start_ns=3,base=ss,loaded=ss,
                  long={"economics":"ok","psychology":"ok"},
                  tasks={"fake":dict(seq,ns=[1]*13509)})
    ref = {"tasks":{"fake":{"n":13509,"outputs":{"lite":"ok"}}}}
    for name in record["long"]:
        ref["tasks"][name]={"outputs":{"lite":"ok"}}
    assert memory_summary(record,"lite",ref)["added_rss"]==0
    ref["tasks"]["economics"]["outputs"]["lite"]="bad"
    reject(lambda:memory_summary(record,"lite",ref))
    ref["tasks"]["economics"]["outputs"]["lite"]="ok"
    ref["tasks"]["fake"]["outputs"]["lite"]="bad"
    reject(lambda:memory_summary(record,"lite",ref))
    print("synthetic checks passed")


if __name__=="__main__":
    args = sys.argv[1:]
    if args==["synthetic"]:
        synthetic()
    elif len(args)==1 and args[0] in CANDIDATES:
        run(args[0])
    elif len(args)==3 and args[0]=="memory":
        memory(args[1])
    elif len(args)==3 and args[0]=="trial":
        trial(args[1],Path(args[2]))
    else:
        raise ValueError("expected a model name or synthetic")
