"""Measure S2 in fresh processes with the original D19 panel and development stream."""
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import numpy as np
import psutil
import fastzero_timing as timing
from fastzero_test import read,save,sha
from row_io import build,DemandEmbedding,RowEmbedding,DYLIB
from trim_rc import TrimEmbedding,OUT,BUDGETS

FILE = Path("m24/row_test.json")
KINDS = ["v1","mapped_v1","adapter","demand","rows",*BUDGETS]
original = timing.loader


def loader(k):
    if k in BUDGETS:
        model = TrimEmbedding(specific_model_path=OUT/k)
    elif k in ("demand","rows"):
        model = (DemandEmbedding if k=="demand" else RowEmbedding)()
    else:
        return original(k)
    return lambda s:next(model.query_embed(s))


def memory(k):
    texts,development = json.load(sys.stdin)
    p = psutil.Process()
    def snap():
        gc.collect()
        x = p.memory_full_info()
        return dict(rss=x.rss,uss=x.uss,process_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result = dict(name=k,before=snap())
    start = time.perf_counter_ns()
    fn = loader(k)
    fn(texts[0])
    result["first_ns"] = time.perf_counter_ns()-start
    result["loaded"] = snap()
    def digest(seq):
        out = hashlib.sha256()
        for s in seq:
            out.update(fn(s))
        return out.hexdigest()
    result["panel"] = digest(texts)
    if digest(texts)!=result["panel"]:
        raise ValueError("replay")
    result["warm"] = snap()
    result["streams"] = {key:digest(seq) for key,seq in development.items()}
    result["end"] = snap()
    print(json.dumps(result))


def verify(rec):
    d = read(Path("m24/d19.json"))
    speed = read(Path("m24/d19_speed.json"))
    if (rec["source"]!=sha(__file__) or rec["panel"]!=speed["panel"] or
            any(sha("m24/"+k)!=v for k,v in rec["sources"].items())):
        raise ValueError("source")
    for k in KINDS:
        reps = [r for r in rec["runs"] if r["name"]==k]
        if len(reps)!=3 or any(r["streams"]!=reps[0]["streams"] or r["panel"]!=reps[0]["panel"] for r in reps):
            raise ValueError("inconsistent run")
        if k not in BUDGETS:
            v1 = k in KINDS[:2]
            key = "v1" if v1 else "adapter"
            if (any(r["vectors"]!=reps[0]["panel"] for r in speed["memory"] if r["k"]==key) or
                reps[0]["streams"]!={n:v["control" if v1 else "native"] for n,v in d["tasks"].items()}):
                raise ValueError("D19 vector bytes")
        print(k,np.round(np.median([[(r[s]["rss"]-r["before"]["rss"])/1e6 for s in ("loaded","warm","end")]
                    +[(r["end"]["uss"]-r["before"]["uss"])/1e6,r["end"]["rss"]/1e6,
                      r["end"]["process_peak"]/1e6,r["first_ns"]/1e6] for r in reps],axis=0),2))


def main():
    if FILE.exists() or sys.platform!="darwin":
        raise RuntimeError("requires fresh path on macOS")
    start = time.monotonic()
    compilation = build()
    texts,prior = timing.panel()
    tasks = {t:list(timing.h.load_task(t)[1]) for t in timing.h.TASKS}
    payload = json.dumps([texts,tasks])
    fn = loader("rows")
    with ThreadPoolExecutor(4) as pool:
        h = hashlib.sha256()
        for v in pool.map(fn,texts):
            h.update(v)
        if h.hexdigest()!=next(r["vectors"] for r in read(Path("m24/d19_speed.json"))["memory"] if r["k"]=="adapter"):
            raise ValueError("concurrent output")
    bad = RowEmbedding().model._native
    with open("/dev/null","rb") as fake:
        bad.file.close()
        try:
            bad.encode("test")
        except ValueError as e:
            if "closed" not in str(e):
                raise
        else:
            raise AssertionError("closed file")
    runs = []
    rng = np.random.default_rng(timing.h.SEED+29)
    for rep in range(3):
        for k in rng.permutation(KINDS).tolist():
            if time.monotonic()-start>600 or sha(DYLIB)!=compilation["lib"]:
                raise RuntimeError("cap or library identity")
            raw = subprocess.check_output([sys.executable,__file__,k],text=True,input=payload)
            r = json.loads(raw)
            runs.append(r)
            print(rep,k,*[round((r[s]["rss"]-r["before"]["rss"])/1e6,2) for s in ("loaded","warm","end")],flush=True)
    rec = dict(source=sha(__file__),platform=platform.platform(),compilation=compilation,
               sources={f:sha("m24/"+f) for f in ("d19.json","d19_speed.json","trim_rc.py","trim_rc.json",
                       "fastzero_timing.py","row_io.py","row_io.h","native_public.cpp","term_native.cpp")},
               panel=prior["panel"],concurrent=h.hexdigest(),counts={k:len(v) for k,v in tasks.items()},
               runs=runs,seconds=time.monotonic()-start)
    verify(rec)
    save(FILE,rec)


if __name__=="__main__":
    if sys.argv[1:]==["verify"]:
        verify(read(FILE))
    elif len(sys.argv)>1:
        memory(sys.argv[1])
    else:
        main()
