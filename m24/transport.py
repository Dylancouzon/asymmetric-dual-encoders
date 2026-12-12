"""U13. Coordinate-wise distribution transport from training-only samples."""
import json
import os
import sys
import time
import numpy as np
from kernels import sha


def fit(z,t):
    levels = np.linspace(0,1,129)
    x,y = [np.quantile(v,levels,axis=0).T.copy().astype("f") for v in (z,t)]
    if not (np.diff(x,axis=1)>0).all():
        raise ValueError("degenerate knot")
    a = t.std(0)/z.std(0)
    return x,y,a,t.mean(0)-a*z.mean(0)


def main(expected):
    if sha("inputs.npz")!=expected or os.environ["VECLIB_MAXIMUM_THREADS"]!="7":
        raise ValueError("inputs or thread budget")
    with np.load("inputs.npz") as f:
        z,t = f["z"],f["t"]
    rec = dict(script=sha(__file__),inputs=expected,threads=7,numpy=np.__version__,runs=[])
    for n in (512,2048,len(z)):
        start = time.monotonic()
        x,y,a,b = fit(z[:n],t[:n])
        rec["runs"].append(dict(n=n,seconds=time.monotonic()-start))
        print(rec["runs"][-1],flush=True)
    with open("transport.npz","xb") as f:
        np.savez(f,x=x,y=y,a=a,b=b)
    rec["output"] = sha("transport.npz")
    with open("transport.json","x") as f:
        json.dump(rec,f,indent=2)


if __name__=="__main__":
    main(sys.argv[1])
