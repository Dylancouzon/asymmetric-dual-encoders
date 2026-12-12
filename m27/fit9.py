"""R9 isolated training. No network, model loads, or evaluation."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import load_npz
import scipy
from solver import solve


def digest(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def train(k, smoke):
    start = time.monotonic()
    job = json.loads(Path("job.json").read_text())
    file = {"even":"windows","odd":"windows","full":"windows","sorted":"sorted","byte":"byte"}[k]+".npz"
    for path in (file,"target.npy"):
        if digest(path)!=job["assets"][path]:
            raise ValueError(path)
    x = load_npz(file)
    y = np.load("target.npy",mmap_mode="r")
    if len(y)!=x.shape[0] or y.shape!=(131072,1024):
        raise ValueError("shape")
    if k in ("even","odd"):
        i = int(k=="odd")
        x,y = x[i::2],y[i::2]
    stem = ("smoke_" if smoke else "")+k
    dest = Path(stem+".npy")
    receipt = dest.with_suffix(".json")
    meta = dict(source=digest("job.json"),worker=digest(__file__),solver=digest("solver.py"),
                numpy=np.__version__,scipy=scipy.__version__,label=stem)
    if receipt.exists():
        rec = json.loads(receipt.read_text())
        if any(rec[a]!=v for a,v in meta.items()) or rec["sha"]!=digest(dest):
            raise ValueError("resume")
        print("verified",stem)
        return
    for n in ((128,1024) if smoke else (len(y),)):
        print("begin",stem,n,round(time.monotonic()-start,2))
        m,err = solve(x[:n],y[:n])
        print("end",stem,n,err,round(time.monotonic()-start,2))
    with dest.open("xb") as f:
        np.save(f,m)
    with receipt.open("x") as f:
        json.dump(dict(meta,n=n,error=err,sha=digest(dest),seconds=time.monotonic()-start),f,indent=2)


if __name__=="__main__":
    train(sys.argv[1],sys.argv[2:] == ["smoke"])
