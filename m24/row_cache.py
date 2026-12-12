"""S3. Memory accounting and deliberately cache-unfriendly row reads on macOS."""
import ctypes as ct
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
import psutil
import deployment_limits as broad
import row_speed as speed
import row_test as mem
from row_io import RowEmbedding,DEFAULT,MODEL,DYLIB,sha
from public_words import read,save

FILE = Path("m24/row_cache.json")
kernel = ct.CDLL(None).proc_pid_rusage
kernel.argtypes = [ct.c_int,ct.c_int,ct.c_void_p]
kernel.restype = ct.c_int


def snap():
    gc.collect()
    p = psutil.Process()
    x = p.memory_full_info()
    # SDK sys/resource.h rusage_info_v2: UUID followed by 18 uint64 values.
    v = (ct.c_uint64*20)()
    if kernel(os.getpid(),2,ct.byref(v)):
        raise RuntimeError("rusage")
    return dict(rss=x.rss,uss=x.uss,resident=v[8],footprint=v[9],read=v[18])


def stream(name):
    records = []
    def start(k):
        records.append(snap())
        fn = mem.loader(k)
        records.append(snap())
        count = 0
        def wrapped(s):
            nonlocal count
            result = fn(s)
            count += 1
            if count in broad.COUNTS:
                records.append(snap())
            return result
        return wrapped
    broad.loader = start
    broad.memory(name)
    print(json.dumps(records))


def stress(texts):
    x = RowEmbedding()
    obj = x.model._native
    def trial():
        times = []
        digest = hashlib.sha256()
        before = snap()
        for text in texts:
            t = time.perf_counter_ns()
            v = next(x.query_embed(text))
            times.append(time.perf_counter_ns()-t)
            digest.update(v)
        return dict(before=before,after=snap(),vectors=digest.hexdigest(),ns=times)
    trial()
    warm = trial()
    # Use a separate inode. Validate the read-back with the same no-cache hint.
    with tempfile.TemporaryFile(dir=DYLIB.parent,buffering=0) as fp:
        fd = fp.fileno()
        fcntl.fcntl(fd,fcntl.F_NOCACHE,1)
        with open(DEFAULT/"model.safetensors","rb") as f:
            while data:=f.read(1024**2):
                if fp.write(data)!=len(data):
                    raise OSError("short write")
        os.fsync(fd)
        fp.seek(0)
        if hashlib.file_digest(fp,"sha256").hexdigest()!=MODEL:
            raise ValueError("model copy")
        os.dup2(fd,obj.file.fileno())
        cold = trial()
    return dict(warm=warm,no_cache=cold)


def verify(r):
    a,b = read(mem.FILE),read(speed.FILE)
    if (r["script"]!=sha(__file__) or r["test"]!=sha(mem.FILE) or r["speed"]!=sha(speed.FILE)
            or a["compilation"]["lib"]!=b["library"] or r["library"]!=b["library"]):
        raise ValueError("evidence binding")
    for k,(rec,points) in r["broad"].items():
        ref = b if k=="rows" else read(broad.FILE)
        exp = next(item for item in ref["memory"] if item["kind"]==k)
        if len(points)!=5 or any(exp[key]!=rec[key] for key in ("panel","vectors")):
            raise ValueError("broad parity")
        print(k,points[0],points[-1])
        print("deltas MB",{key:round((points[-1][key]-points[0][key])/1e6,2) for key in points[0]})
    for k,data in r["stress"].items():
        if len(data["ns"])!=512 or min(data["ns"])<=0 or data["vectors"]!=a["concurrent"]:
            raise ValueError("D19 parity")
        print(k,"encode ms",np.quantile(data["ns"],[.5,.95])/1e6,
              "MB read",(data["after"]["read"]-data["before"]["read"])/1e6)


if __name__=="__main__":
    if sys.argv[1:]==["verify"]:
        verify(read(FILE))
    elif len(sys.argv)>1:
        stream(sys.argv[1])
    else:
        if FILE.exists() or sha(DYLIB)!=read(speed.FILE)["library"]:
            raise ValueError("existing receipt or library changed")
        mem.verify(read(mem.FILE))
        speed.verify(read(speed.FILE))
        r = dict(script=sha(__file__),library=sha(DYLIB),test=sha(mem.FILE),speed=sha(speed.FILE),broad={})
        for k in ("rows","v1"):
            result = subprocess.check_output([sys.executable,__file__,k],text=True,timeout=110)
            r["broad"][k] = list(map(json.loads,result.splitlines()))
            print(r["broad"][k],flush=True)
        r["stress"] = stress(mem.timing.panel()[0])
        verify(r)
        save(FILE,r)
