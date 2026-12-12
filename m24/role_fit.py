"""U24. Solve nested ridge regressions from sufficient statistics alone."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

ARMS = {"ordered":64,"tied":32,"shared":1}
PENALTY = 64.


def sha(p):
    with open(p,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def collapse(gram,rhs,groups,width):
    n = len(gram)
    if groups*width==n:
        return gram,rhs
    # Original feature rows are indexed by side, marker, principal direction.
    k = n//(groups*width)
    return (gram.reshape(k,n//k,k,n//k).sum((0,2)),rhs.reshape(k,n//k,-1).sum(0))


def solve(gram,rhs):
    a = gram.astype("d")
    a.flat[::len(a)+1] += PENALTY
    b = rhs.astype("d")
    beta = np.linalg.solve(a,b)
    err = float(np.linalg.norm(a@beta-b)/np.linalg.norm(b))
    if not err<1.e-8:
        raise ValueError("solve")
    return beta.astype("f"),err


def check():
    rng = np.random.default_rng(20261211)
    x,y = rng.normal(size=(48,64*3)),rng.normal(size=(48,13))
    for g in ARMS.values():
        a,b = collapse(x.T@x,x.T@y,g,3)
        pooled = x.reshape(48,-1,g*3).sum(1)
        np.testing.assert_allclose(a,pooled.T@pooled,atol=1.e-10)
        np.testing.assert_allclose(b,pooled.T@y,atol=1.e-10)
        beta,_ = solve(a,b)
        gold = np.linalg.lstsq(np.vstack([pooled,np.eye(g*3)*8]),
                               np.vstack([y,np.zeros((g*3,13))]),rcond=None)[0]
        np.testing.assert_allclose(beta,gold,atol=1.e-6)
    print("synthetic systems verified",flush=True)


def run():
    check()
    job = json.loads(Path("role_job.json").read_text())
    if (sha("stats.npz")!=job["stats"] or sha(__file__)!=job["worker"] or
        job["n"]!=307244 or os.getloadavg()[0]>26):
        raise ValueError("worker inputs or load")
    with np.load("stats.npz") as f:
        gram,rhs = f["gram"],f["rhs"]
    if gram.shape!=(8192,8192) or rhs.shape!=(8192,1024):
        raise ValueError("shape")
    np.testing.assert_allclose(gram,gram.T,rtol=1.e-6,atol=1.e-7)
    out,meta = {},{}
    for name,groups in reversed(list(ARMS.items())):
        if os.getloadavg()[0]>26:
            raise RuntimeError("load")
        start = time.monotonic()
        beta,err = solve(*collapse(gram,rhs,groups,128))
        out[name] = beta
        meta[name] = dict(error=err,seconds=time.monotonic()-start,bytes=beta.nbytes)
        print(name,meta[name],os.getloadavg()[0],flush=True)
    with open("role_out.npz","xb") as f:
        np.savez(f,**out)
    with open("role_receipt.json","x") as f:
        json.dump(dict(job=sha("role_job.json"),out=sha("role_out.npz"),meta=meta,numpy=np.__version__),f)


if __name__=="__main__":
    {"check":check,"run":run}[sys.argv[1]]()
