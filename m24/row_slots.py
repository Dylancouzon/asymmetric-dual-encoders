"""S4 fixed-size per-process cache. Only the frozen D19 file is supported."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
import row_io as io
import row_cache as probe
import row_test as mem
import row_speed as speed
from public_words import read,save,sha

FILE = Path("m24/row_slots.json")
NPZ = FILE.with_suffix(".npz")
LIB = io.OUT/"slots.dylib"
KEYS = ["first","repeat","development"]


def build():
    src = io.OUT/"rows.cpp"
    previous = read(mem.FILE)["compilation"]
    if not src.exists():
        io.build()
    if sha(src)!=previous["generated"] or sha("m24/row_io.h")!=previous["row_io.h"]:
        raise ValueError("source")
    header = Path("m24/row_io.h").read_text()
    text = src.read_text()
    if not text.startswith(header):
        raise ValueError("header")
    target = io.OUT/"slots.cpp"
    target.write_text(header.replace("*fetch(","*disk_fetch(")+Path("m24/row_slots.h").read_text()+text[len(header):])
    subprocess.run(io.FLAGS+[str(target),"-o",str(LIB)],check=True)
    return dict(header=sha("m24/row_slots.h"),compiled=sha(target),library=sha(LIB),parent=sha(mem.FILE))


def trial(encode,texts):
    h = hashlib.sha256()
    times = []
    before = probe.snap()
    for text in texts:
        t = time.perf_counter_ns()
        v = encode(text)
        times.append(time.perf_counter_ns()-t)
        h.update(v)
    return dict(before=before,after=probe.snap(),digest=h.hexdigest(),ns=times)


def test(mode):
    texts,tasks = json.load(sys.stdin)
    io.DYLIB = LIB
    base = probe.snap()
    model = io.RowEmbedding()
    def call(s):
        return next(model.query_embed(s))
    with tempfile.TemporaryFile(dir=LIB.parent,buffering=0) as fp:
        if mode=="stress":
            fd = fp.fileno()
            fcntl.fcntl(fd,fcntl.F_NOCACHE,1)
            with open(io.DEFAULT/"model.safetensors","rb") as f:
                while data:=f.read(1024**2):
                    if fp.write(data)!=len(data):
                        raise OSError("short write")
            os.fsync(fd)
            fp.seek(0)
            if hashlib.file_digest(fp,"sha256").hexdigest()!=io.MODEL:
                raise ValueError("copy")
            os.dup2(fd,model.model._native.file.fileno())
        r = dict(base=base,first=trial(call,texts),repeat=trial(call,texts))
        r["tasks"] = {k:trial(call,v) for k,v in tasks.items()}
        with ThreadPoolExecutor(4) as pool:
            h = hashlib.sha256()
            for y in pool.map(call,texts):
                h.update(y)
        n = ct.CDLL(str(LIB.resolve())).slots_size
        n.restype = ct.c_uint64
        print(json.dumps(dict(**r,concurrent=h.hexdigest(),bytes=n())))


def check(r):
    parent = read(mem.FILE)
    expected = parent["concurrent"]
    tasks = next(v["streams"] for v in parent["runs"] if v["name"]=="adapter")
    if r["concurrent"]!=expected or any(r[k]["digest"]!=expected for k in KEYS[:2]) or {
            k:v["digest"] for k,v in r["tasks"].items()}!=tasks:
        raise ValueError("vector hash")
    for name,group in zip(KEYS,[[r["first"]],[r["repeat"]],list(r["tasks"].values())],strict=True):
        times = np.concatenate([v["ns"] for v in group])
        if len(times)!=(13509 if name=="development" else 512) or times.min()<=0:
            raise ValueError("coverage")
        print(name,np.round(np.quantile(times,[.5,.95,.99])/1e6,4),
              "disk MB",sum(v["after"]["read"]-v["before"]["read"] for v in group)/1e6,
              "added RSS MB",(group[-1]["after"]["rss"]-r["base"]["rss"])/1e6,flush=True)
    print("cache",r["bytes"])


def verify(r):
    if (r["source"]!=sha(__file__) or r["build"]["header"]!=sha("m24/row_slots.h") or
            r["build"]["parent"]!=sha(mem.FILE) or sha(NPZ)!=r["raw"] or r["timing"]!=speed.provenance()):
        raise ValueError("sources")
    for name in ("normal","stress"):
        print(name)
        check(r[name])
    with np.load(NPZ) as f,np.load("m24/d19_speed.npz") as d:
        for key in ("order","indexes"):
            np.testing.assert_array_equal(f[key],d[key])
        a = f["raw"]
        if a.shape!=(4,12,512,3) or (np.diff(a,axis=3)<=0).any():
            raise ValueError("timer")
        for j,(model,n,k) in enumerate(speed.CELLS):
            t = a[:,j].transpose(2,0,1)
            m = r["metrics"][f"{model}_{n}_{k}"]
            for key,dt in (("ms",t[2]-t[0]),("encode_ms",t[1]-t[0])):
                np.testing.assert_allclose(m[key],np.quantile(dt,[.5,.95])/1e6,rtol=0,atol=1e-10)
            print(model,n,k,np.round(m["ms"],4))


def main():
    if FILE.exists() or NPZ.exists():
        raise FileExistsError(FILE)
    start = time.monotonic()
    r = dict(source=sha(__file__),build=build(),timing=speed.provenance())
    t = mem.timing
    texts,prior = t.panel()
    payload = json.dumps([texts,{k:list(t.h.load_task(k)[1]) for k in t.h.TASKS}])
    for mode in ("normal","stress"):
        r[mode] = json.loads(subprocess.check_output([sys.executable,__file__,mode],text=True,input=payload,timeout=110))
        check(r[mode])
    io.DYLIB = LIB
    t.FILE,t.KINDS,t.CELLS = FILE,speed.NAMES,speed.CELLS
    t.h.CELLS = t.CELLS
    t.loader = mem.loader
    t.st.update(texts=texts,prior=prior)
    t.h.measure = t.samples
    t.h.main()
    if sha(LIB)!=r["build"]["library"] or time.monotonic()-start>300:
        raise ValueError("identity or cap")
    r.update(metrics=t.st["metrics"],raw=sha(NPZ),panel=prior["panel"],cells=list(map(list,t.CELLS)))
    verify(r)
    save(FILE,r)


if __name__=="__main__":
    if sys.argv[1:]==["verify"]:
        verify(read(FILE))
    elif len(sys.argv)>1:
        test(sys.argv[1])
    else:
        main()
