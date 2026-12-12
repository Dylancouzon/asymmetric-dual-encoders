"""Verify and score the half-fit and joint R9 variants."""
import hashlib
import tempfile
from pathlib import Path

import numpy as np
from characters import design
from prepare9 import sorted_windows
from dev import HOME, evaluate, normalized, sha, read, TASKS
from linear import bind, frozen, variant

SRC = HOME/"r9"


def models():
    job = read(SRC/"job.json")
    if job["code"]!=sha("m27/prepare9.py") or job["design"]!=sha("m27/characters.py"):
        raise ValueError("training code")
    meta = dict(script=sha(__file__), job=job, fits={},linear=sha("m27/linear.py"),
                cpp=sha("m27/linear.cpp"),d19=sha("m24/d19.json"))
    m = {}
    for k in ("byte","sorted","even","odd","full"):
        fit = read(SRC/(k+".json"))
        path = SRC/(k+".npy")
        if (fit["worker"]!=sha("m27/fit9.py") or fit["solver"]!=sha(SRC/"solver.py")
            or fit["source"]!=sha(SRC/"job.json") or fit["sha"]!=sha(path) or fit["label"]!=k
            or fit["n"]!=(65536 if k in ("even","odd") else 131072)):
            raise ValueError(k)
        m[k] = np.load(path,mmap_mode="r")
        meta["fits"][k] = fit
    rec = read(Path("m27/characters.json"))
    meta["reproduced"] = hashlib.sha256(m["full"].tobytes()).hexdigest()==rec["meta"]["models"]["residual"]
    print("full training reproduced",meta["reproduced"])
    return m,meta


def run(root):
    m,meta = models()
    model = variant(frozen(),disable_words=True)
    delta = bind(root)
    def encode(texts,z):
        base = np.empty_like(z)
        short = []
        for i,s in enumerate(texts):
            _,ids,_,_,v = model.encode(s,True)
            base[i] = normalized(v+delta(model,ids))
            short.append(len(set(ids[1:-1]))<=32)
        b,x = design(texts)
        y = sorted_windows(texts)
        out = dict(parent=base,byte=normalized(z+b@m["byte"]),sorted=normalized(z+y@m["sorted"]))
        for k in ("even","odd","full"):
            d = x@m[k]
            out[k] = normalized(z+d)
            out[k+"_joint"] = normalized(base+d)
        out["gate"] = np.where(np.array(short)[:,None],out["full_joint"],base)
        return out
    evaluate("r9",encode,meta,[("full","sorted"),("full","byte"),("full_joint","full"),
              ("gate","full_joint")]+[(k,"parent") for k in ("even_joint","odd_joint","full_joint","gate")],extra=True)
    with np.load(HOME/"r9.npz") as new,np.load(HOME/"linear.npz") as old,np.load(HOME/"characters.npz") as orig:
        for task in (*TASKS,"economics","psychology"):
            np.testing.assert_array_equal(new[task+"_parent"],old[task+"_fallback_plus"])
            np.testing.assert_array_equal(new[task+"_full"],orig[task+"_residual"])
    print("parents reproduced")


if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=HOME) as root:
        run(Path(root))
