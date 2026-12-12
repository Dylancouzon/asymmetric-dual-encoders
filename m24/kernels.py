"""Numerical diagnostic only. Run from the private scratch folder on the Studio."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            h.update(chunk)
    return h.hexdigest()


def kernel(a,b):
    return (1.+a@b.T)**2


def run(z,t,q):
    # Solve the dot product in primal form. Use double precision for the dual.
    z,t,q = [v.astype("d") for v in (z,t,q)]
    y = t-z
    gram = z.T@z+16*np.eye(1024)
    rhs = z.T@y
    beta = np.linalg.solve(gram,rhs)
    lin = q@beta
    a = kernel(z,z)
    a.flat[::len(a)+1] += 16.
    alpha = np.linalg.solve(a,y)
    err = float(np.linalg.norm(a@alpha-y)/np.linalg.norm(y))
    if err>1.e-8 or not np.isfinite(err):
        raise ValueError("dual residual")
    del a
    poly = np.vstack([kernel(q[i:i+256],z)@alpha for i in range(0,len(q),256)])
    if not np.isfinite(lin).all() or not np.isfinite(poly).all():
        raise ValueError("nonfinite")
    return lin.astype("f"),poly.astype("f"),err


def main(expected):
    if sha("inputs.npz")!=expected:
        raise ValueError("input digest")
    if os.getenv("VECLIB_MAXIMUM_THREADS")!="8":
        raise ValueError("set thread cap")
    with np.load("inputs.npz") as f:
        z,t,q = [f[k] for k in ("z","t","q")]
    if z.shape!=t.shape or z.shape!=(27329,1024) or q.shape!=(13509,1024):
        raise ValueError("shape")
    for v in (z,t,q):
        np.testing.assert_allclose(np.linalg.norm(v,axis=1),1,atol=1.e-5)
    rec = dict(inputs=expected,script=sha(__file__),numpy=np.__version__,threads=8,penalty=16,runs=[])
    for n in (512,2048,len(z)):
        if os.getloadavg()[0]>24:
            raise RuntimeError("busy shared host")
        start = time.monotonic()
        count = len(q) if n==len(z) else 128
        lin,poly,error = run(z[:n],t[:n],q[:count])
        rec["runs"].append(dict(n=n,outputs=count,seconds=time.monotonic()-start,residual=error))
        print(json.dumps(rec["runs"][-1]),flush=True)
    with open("output.npz","xb") as f:
        np.savez(f,linear=lin,poly=poly)
    rec["output"] = sha("output.npz")
    with open("run.json","x") as f:
        json.dump(rec,f,indent=2)
    print(rec["output"],flush=True)


if __name__=="__main__":
    main(sys.argv[1])
