"""Recompute U8/U9 paired differences directly from the packed top-ten hits."""
import json
from pathlib import Path
import sys

import numpy as np
from compare import bootstrap, SEED, DRAWS
from prepare import sha


def verify(tag):
    path = Path("m24")/tag
    rec = json.loads(path.with_suffix(".json").read_text())
    if sha(path.with_suffix(".npz"))!=rec["paired"] or rec["u7"]!=sha("m24/u7.json"):
        raise ValueError("receipt")
    if json.loads(Path("m24/u7.json").read_text())["paired"]!=sha("m24/u7.npz"):
        raise ValueError("U7")
    if (rec["seed"],rec["draws"])!=(SEED,DRAWS):
        raise ValueError("bootstrap")
    rng = np.random.default_rng(SEED)
    points,draws = [],[]
    w = np.log(2.)/np.log(np.arange(2,12))
    with np.load(path.with_suffix(".npz")) as new,np.load("m24/u7.npz") as control:
        for task in ("squad","esci","physics","programmers"):
            key = task+"_"
            half = "source" if task in ("squad","esci") else "forums"
            ref = Path(f"m24/u1_{half}.json")
            info = rec["tasks"][task]
            if info["ref"]!=sha(ref) or json.loads(ref.read_text())["paired_sha256"]!=sha(ref.with_suffix(".npz")):
                raise ValueError("v1")
            with np.load(ref.with_suffix(".npz")) as v1:
                ids = v1[key+"qids"].tolist()
                ideal = v1[key+"ideal_count"].astype(int)
                values = {}
                for arm,v in info["ndcg"].items():
                    p = (v1[key+"v1"] if arm=="v1" else control[key+"correction"]
                         if arm=="u7" else new[key+arm])
                    hit = np.unpackbits(p,axis=1)
                    if hit[:,10:].any() or (hit.sum(1)>ideal).any() or min(ideal)<1:
                        raise ValueError("hits")
                    values[arm] = (hit[:,:10]*w).sum(1)/w.cumsum()[ideal-1]
                    np.testing.assert_allclose(values[arm].mean(),v,rtol=0,atol=1.e-12)
                delta = np.column_stack([values[a]-values[b] for a,b in
                                         (k.split(" minus ") for k in rec["changes"])])
                points.append(delta.mean(0))
                draws.append(bootstrap(task,ids,delta,rng)[1])
    summary = np.vstack([np.mean(points,axis=0),np.quantile(np.mean(draws,axis=0),[.025,.975],axis=0)]).T
    np.testing.assert_allclose(summary,list(rec["changes"].values()),rtol=0,atol=1.e-12)
    print(tag,"verified",len(rec["changes"]),"contrasts")


if __name__=="__main__":
    for name in sys.argv[1:]:
        verify(name)
