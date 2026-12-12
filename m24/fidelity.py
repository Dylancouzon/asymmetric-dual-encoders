"""D24. Search fidelity to each query encoder's own exact Qdrant results."""
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from qdrant_client import models as m
import fastzero_timing as d
from fastzero_timing import h,read,sha

FILE = Path("m24/d24.json")
RAW = FILE.with_suffix(".npz")
ENCODERS = ("v1","adapter")
OPTIONS = {
    "exact":m.SearchParams(exact=True,quantization=m.QuantizationSearchParams(ignore=True)),
    "binary2":m.SearchParams(hnsw_ef=64,quantization=m.QuantizationSearchParams(rescore=True,oversampling=2.)),
    "binary4":m.SearchParams(hnsw_ef=256,quantization=m.QuantizationSearchParams(rescore=True,oversampling=4.)),
    "original":m.SearchParams(hnsw_ef=256,quantization=m.QuantizationSearchParams(ignore=True))}
CELLS = [(name,k) for name in OPTIONS for k in ((101,) if name=="exact" else (10,100))]
N = 512


def plan():
    rng = np.random.default_rng(h.SEED)
    return np.array([rng.permutation(2*len(CELLS)) for _ in range(N)])


def stamp():
    return dict(script=sha(__file__),launcher=sha(h.__file__),driver=sha(d.__file__),
                timing=sha(d.FILE),prior=sha("m24/u57_speed.json"),seed=h.SEED,
                encoders=list(ENCODERS),cells=[list(k) for k in CELLS],
                params={k:v.model_dump(mode="json") for k,v in OPTIONS.items()})


def summarize(rows):
    np.testing.assert_array_equal(rows["order"],plan())
    ties,metrics = {},{}
    for name,k in CELLS:
        key = name+str(k)
        a,y = rows[key],rows[key+"_score"]
        if (a.shape!=(2,N,k) or y.shape!=a.shape or a.dtype!=np.uint64 or not np.isfinite(y).all()
            or (np.diff(y,axis=2)>0).any() or (np.diff(np.sort(a,axis=2),axis=2)==0).any()):
            raise ValueError(key)
        if name=="exact":
            for j in (10,100):
                ties[str(j)] = (y[:,:,j]==y[:,:,j-1]).sum(1).tolist()
            continue
        for j in sorted({10,k}):
            target = rows["exact101"][:,:,:j]
            counts = np.array([[len(set(x)&set(z)) for x,z in zip(p,q,strict=True)]
                               for p,q in zip(target,a,strict=True)])
            pair = counts[1]-counts[0]
            metrics[f"{key}_of_{j}"] = dict(fraction=(counts.mean(1)/j).tolist(),
                delta=float(pair.mean()/j),more=int((pair>0).sum()),fewer=int((pair<0).sum()))
    return dict(exact_ties=ties,metrics=metrics)


def verify():
    meta = read(FILE)
    if meta["spec"]!=stamp() or sha(RAW)!=meta["raw"]:
        raise ValueError("receipt")
    with np.load(RAW) as rows:
        s = summarize(rows)
        if s!=meta["result"]:
            raise ValueError("replay")
        print("ties",s["exact_ties"])
        for k,v in s["metrics"].items():
            print(k,v)


def sample(client):
    start = time.monotonic()
    panel,prior = d.panel()
    timing = read(d.FILE)
    graph = h.snapshot(client)
    if (len(panel)!=N or graph!=prior["graph"] or graph["status"]!="green"
        or prior["params"]!=OPTIONS["binary4"].model_dump(mode="json")
        or client.info().version!=prior["server"] or version("qdrant-client")!=prior["client"]
        or timing["prior"]!=sha("m24/u57_speed.json") or timing["script"]!=sha(d.__file__)
        or timing["launcher"]!=sha(h.__file__)):
        raise ValueError("service or panel")
    vectors = []
    for k in ENCODERS:
        fn = d.loader(k)
        a = np.stack([fn(q) for q in panel])
        if a.shape!=(N,1024) or {hashlib.sha256(a).hexdigest()}!={u["vectors"] for u in timing["memory"] if u["k"]==k}:
            raise ValueError("vectors")
        vectors.append(a.tolist())
    rows = dict(order=plan())
    for name,k in CELLS:
        rows[name+str(k)] = np.empty((2,N,k),"u8")
        rows[name+str(k)+"_score"] = np.empty((2,N,k),"f8")
    for i,order in enumerate(rows["order"]):
        for cell in order:
            enc,j = divmod(int(cell),len(CELLS))
            name,k = CELLS[j]
            hits = client.query_points(h.NAME,query=vectors[enc][i],using="dense",limit=k,
                search_params=OPTIONS[name],with_vectors=False,with_payload=False).points
            if len(hits)!=k or len(set(p.id for p in hits))!=k:
                raise ValueError("count")
            rows[name+str(k)][enc,i] = [p.id for p in hits]
            rows[name+str(k)+"_score"][enc,i] = [p.score for p in hits]
        elapsed = time.monotonic()-start
        if elapsed>600:
            raise TimeoutError()
        if i in (0,31) or (i+1)%128==0:
            print(i+1,"queries per encoder",round(elapsed,2),flush=True)
    if graph!=h.snapshot(client):
        raise ValueError("changed graph")
    result = summarize(rows)
    with RAW.open("xb") as f:
        np.savez_compressed(f,**rows)
    with FILE.open("x") as f:
        json.dump(dict(label="D24 deployment fidelity only",spec=stamp(),raw=sha(RAW),result=result),
                  f,indent=2,allow_nan=False)
        f.write("\n")
    verify()


if __name__=="__main__":
    if sys.argv[1:]==["verify"]:
        verify()
    elif len(sys.argv)==1 and not FILE.exists() and not RAW.exists():
        h.measure = sample
        h.main()
    else:
        raise ValueError("use verify with an existing receipt")
