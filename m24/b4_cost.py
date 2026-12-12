"""B4 development-only repeats of G18 and the S3 disk stress."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time
import numpy as np
import psutil
import compact_check as old
import compact_zero as compact
from row_cache import snap
from public_words import read,save,sha

ROOT = Path("m24")
FILE = ROOT/"b4_cost.json"
SEEDS = (20261213,20261214,20261215)
KINDS = ("v1","compact")
t = old.t


def memory(kind):
    panel,tasks = json.load(sys.stdin)
    def snapshot():
        s = snap()
        return {k:s[k] for k in ("rss","resident","footprint","read")}|{
            "peak":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    base = snapshot()
    start = time.perf_counter_ns()
    model = compact.CompactEmbedding() if kind!="v1" else old.cost.original_loader("v1")
    def call(s):
        return model(s) if kind=="v1" else next(model.query_embed(s))
    if kind!="stress":
        call(panel[0])
        first = time.perf_counter_ns()-start
    else:
        first = None
    result = dict(kind=kind,base=base,first_ns=first,loaded=snapshot())
    def measure(seq):
        h = hashlib.sha256()
        times = []
        before = snapshot()
        for s in seq:
            now = time.perf_counter_ns()
            x = call(s)
            times.append(time.perf_counter_ns()-now)
            h.update(x)
        return dict(before=before,after=snapshot(),digest=h.hexdigest(),ns=times)
    with tempfile.TemporaryFile(dir=compact.OUT,buffering=0) as out:
        if kind=="stress":
            fd = out.fileno()
            fcntl.fcntl(fd,fcntl.F_NOCACHE,1)
            with compact.MODEL.open("rb") as src:
                while data:=src.read(2**20):
                    if out.write(data)!=len(data):
                        raise OSError("short write")
            os.fsync(fd)
            out.seek(0)
            if hashlib.file_digest(out,"sha256").hexdigest()!=read(compact.LOCK)["files"]["model.safetensors"]["sha"]:
                raise ValueError("copy")
            del data
            os.dup2(fd,model.model._native.file.fileno())
        result.update(first=measure(panel),repeat=measure(panel))
        result["tasks"] = {k:measure(v) for k,v in tasks.items()}
    print(json.dumps(result))


def checked_panels():
    panels,prior = old.cost.panels()
    ref = read(old.FILE)
    if set(panels)!={"normal","long"} or any(old.docs.digest(v)!=ref[k]["digest"] for k,v in panels.items()):
        raise ValueError("G18 panels changed")
    return panels,prior


def trial(seed):
    panels,prior = checked_panels()
    t.loader = old.loader
    t.KINDS = ("v1","mapped_v1","compact")
    t.CELLS = t.h.CELLS = old.CELLS
    t.h.SEED = seed
    def samples(client):
        for k,seq in panels.items():
            t.FILE = ROOT/f"b4_{seed}_{k}.npz"
            t.st.update(texts=seq,prior=prior)
            t.samples(client)
    t.h.measure = samples
    t.h.main()


def launch(*args,payload=""):
    p = subprocess.Popen([sys.executable,"-B",__file__,*map(str,args)],text=True,stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE,start_new_session=True)
    try:
        out,_ = p.communicate(payload,timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGTERM)
        p.wait(timeout=10)
        raise
    if p.returncode:
        raise RuntimeError((p.returncode,out[-500:]))
    return out


def provenance():
    if old.sources()!=read(old.CHECK)["sources"]:
        raise ValueError("G18 changed")
    return {k:sha(ROOT/k) for k in ("b4_cost.py","compact_check.json","compact_speed.json","row_cache.py",
                                    "d19.json","d19_speed.json","fastzero_timing.py","native_timing.py")}


def summary(rec):
    if rec["pins"]!=provenance():
        raise ValueError("source")
    raw = ROOT/"b4_memory.npz"
    if sha(raw)!=rec["memory_hash"]:
        raise ValueError("memory")
    panel = read(old.CHECK)["memory"][0]["panel"]
    v1 = read(ROOT/"d19.json")["tasks"]
    v1panel = next(r["vectors"] for r in read(ROOT/"d19_speed.json")["memory"] if r["k"]=="v1")
    out = {"memory":{},"cells":{}}
    if tuple(r["kind"] for r in rec["memory"])!=(*KINDS,*KINDS[::-1],*KINDS,"stress"):
        raise ValueError("process roster")
    with np.load(raw) as data:
        for i,r in enumerate(rec["memory"]):
            if len(r["idle"][-1])!=5 or np.median(r["idle"][-1])<85:
                raise ValueError("startup idle")
            k = r["kind"]
            expect = v1panel if k=="v1" else panel
            if r["first"]["digest"]!=expect or r["repeat"]["digest"]!=expect:
                raise ValueError("panel")
            if tuple(r["tasks"])!=tuple(t.h.TASKS):
                raise ValueError("tasks")
            for part,n in (("first",512),("repeat",512),("stream",13509)):
                x = data[f"{i}_{part}"]
                if x.shape!=(n,) or min(x)<=0:
                    raise ValueError("stream lengths")
            for name,d in r["tasks"].items():
                if d["digest"]!=(v1[name]["control"] if k=="v1" else read(old.CHECK)["digests"][name]):
                    raise ValueError("vectors")
            times = [np.quantile(data[f"{i}_{part}"],[.5,.95,.99])/1e6 for part in ("first","repeat","stream")]
            end = list(r["tasks"].values())[-1]["after"]
            out["memory"].setdefault(k,[]).append(dict(first_ms=r["first_ns"]/1e6 if r["first_ns"] else None,
                times_ms=np.array(times).tolist(),added_mb=(end["rss"]-r["base"]["rss"])/1e6,total_mb=end["rss"]/1e6,
                peak_mb=end["peak"]/1e6,read_mb=(end["read"]-r["first"]["before"]["read"])/1e6))
    for seed in SEEDS:
        for panel,n in (("normal",512),("long",204)):
            path = ROOT/f"b4_{seed}_{panel}.npz"
            probe = read(ROOT/f"b4_idle_{seed}.json")[-1]
            if (sha(path)!=rec["files"][path.name] or probe!=rec["idle"][str(seed)]
                    or len(probe)!=5 or np.median(probe)<85):
                raise ValueError("trial")
            with np.load(path) as f:
                x = f["raw"]
                if (x.shape!=(4,8,n,3) or np.any(np.diff(x,axis=3)<=0)
                        or f["order"].shape!=(4,8) or f["indexes"].shape!=(4,n)):
                    raise ValueError("timestamps")
                rng = np.random.default_rng(seed)
                for a,b in zip(f["order"],f["indexes"],strict=True):
                    np.testing.assert_array_equal(a,rng.permutation(8))
                    np.testing.assert_array_equal(b,rng.permutation(n))
                for i,(k,threads,hits) in enumerate(old.CELLS):
                    a,m,b = x[:,i].transpose(2,0,1)
                    row = out["cells"].setdefault(f"{panel}_{threads}_{hits}",{})
                    row.setdefault(k,[]).append((np.quantile(b-a,[.5,.95])/1e6).tolist())
                    row.setdefault(k+"_encode",[]).append((np.quantile(m-a,[.5,.95])/1e6).tolist())
    for row in out["cells"].values():
        changes = (np.array(row["compact"])/np.array(row["v1"])-1)*100
        row["range_pct"] = np.quantile(changes,[0,.5,1],axis=0).tolist()
    return out


def wait_idle(tag):
    probes = []
    for _ in range(4):
        p = [psutil.cpu_times_percent(interval=1).idle for _ in range(5)]
        probes.append(p)
        print(tag,p,flush=True)
        with Path("work/m24/b3/idle.jsonl").open("a") as f:
            f.write(json.dumps([time.time_ns(),tag,p])+"\n")
        if np.median(p)>=85:
            return probes
        time.sleep(10)
    raise RuntimeError("idle window missed")


def run():
    rec = dict(pins=provenance(),memory=[],files={},idle={})
    texts = checked_panels()[0]["normal"]
    tasks = {k:list(t.h.load_task(k)[1]) for k in t.h.TASKS}
    payload = json.dumps([texts,tasks])
    raw = {}
    for i,k in enumerate((*KINDS,*KINDS[::-1],*KINDS,"stress")):
        probes = wait_idle("start_"+str(i))
        r = json.loads(launch("memory",k,payload=payload))
        r["idle"] = probes
        for a in ("first","repeat"):
            raw[f"{i}_{a}"] = np.array(r[a].pop("ns"))
        raw[f"{i}_stream"] = np.concatenate([a.pop("ns") for a in r["tasks"].values()])
        rec["memory"].append(r)
        print("measured",k,flush=True)
    path = ROOT/"b4_memory.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream,**raw)
    rec["memory_hash"] = sha(path)
    save(ROOT/"b4_start.json",rec)


def timings():
    rec = read(ROOT/"b4_start.json")
    for seed in SEEDS:
        log = ROOT/f"b4_idle_{seed}.json"
        paths = [ROOT/f"b4_{seed}_{k}.npz" for k in ("normal","long")]
        idle = read(log) if log.exists() else []
        if any(p.exists() for p in paths) and not all(p.exists() for p in paths):
            raise ValueError("partial trial requires inspection")
        if not any(p.exists() for p in paths):
            if log.exists():
                log.rename(ROOT/f"b4_attempt_{seed}_{time.time_ns()}.json")
            idle.extend(wait_idle(seed))
            save(log,idle)
            launch("trial",seed)
        rec["idle"][str(seed)] = idle[-1]
        for panel in ("normal","long"):
            p = ROOT/f"b4_{seed}_{panel}.npz"
            rec["files"][p.name] = sha(p)
        print("done",seed,flush=True)
    rec["summary"] = summary(rec)
    save(FILE,rec)


if __name__=="__main__":
    mode = sys.argv[1]
    if mode=="memory":
        memory(sys.argv[2])
    elif mode=="trial":
        trial(int(sys.argv[2]))
    elif mode=="start":
        run()
    elif mode=="timings":
        timings()
    elif mode=="verify":
        r = read(FILE)
        if r["summary"]!=summary(r):
            raise ValueError("summary")
        print("verified")
