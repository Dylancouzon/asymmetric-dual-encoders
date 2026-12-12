"""Query a disposable copy of the fixed graph. No writes through the Qdrant API."""
from pathlib import Path
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.request import urlopen

import numpy as np
from qdrant_client import QdrantClient,models as m
from rule_scores import models,single
from screen import TASKS,load_task
from compare import SEED
from prepare import sha

BINARY = Path("work/m15/qdrant/qdrant").resolve()
STORAGE = Path("work/m15/e16-quantization-pilot/storage")
NAME = "e16-fiqa-fixed-binary"


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        return s.getsockname()[1]


def snapshot(client):
    c = client.get_collection(NAME)
    return dict(size=c.points_count,indexed=c.indexed_vectors_count,status=c.status.value,
                config=c.config.model_dump(mode="json"))


def measure(client):
    before = snapshot(client)
    if before["indexed"]!=before["size"] or before["size"]!=57638:
        raise ValueError("index mismatch")
    _,trees,fe,tok = models()
    texts = []
    for task in TASKS:
        strings = load_task(task)[1]
        texts.extend(strings[i] for i in np.random.default_rng(SEED).permutation(len(strings))[:32])
    queries = {a:[single(a,s,trees,fe,tok).tolist() for s in texts]
               for a in ("v1","standalone","correction")}
    options = dict(default=None,
        binary2=m.SearchParams(hnsw_ef=64,quantization=m.QuantizationSearchParams(rescore=True,oversampling=2.)),
        binary4=m.SearchParams(hnsw_ef=256,quantization=m.QuantizationSearchParams(rescore=True,oversampling=4.)),
        original=m.SearchParams(hnsw_ef=256,quantization=m.QuantizationSearchParams(ignore=True)),
        exact=m.SearchParams(exact=True,quantization=m.QuantizationSearchParams(ignore=True)))
    def search(q,k):
        start = time.perf_counter_ns()
        r = client.query_points(NAME,query=q,using="dense",limit=10,search_params=options[k],
                                with_vectors=False,with_payload=False)
        result = [int(pt.id) for pt in r.points]
        ms = (time.perf_counter_ns()-start)/1e6
        if len(set(result))!=10:
            raise ValueError("wrong number of hits")
        return result,ms
    for name,q in queries.items():
        for i in range(8):
            search(q[i],"default")
            if name=="v1":
                for k in options:
                    search(q[i],k)
    print("three encoder paths accepted",flush=True)
    out = {k:[] for k in options}
    ms = {k:[] for k in options}
    rng = np.random.default_rng(SEED)
    for i,q in enumerate(queries["v1"]):
        for k in rng.permutation(list(options)):
            found,latency = search(q,k)
            out[k].append(found)
            ms[k].append(latency)
        if i%32==0:
            print(i,flush=True)
    if before!=snapshot(client):
        raise ValueError("collection changed")
    report = dict(label="ANN fidelity only. Unrelated development queries. No relevance claims.",
                  n=len(texts),collection=NAME,source=str(STORAGE),snapshot=before,script=sha(__file__),
                  qdrant=sha(BINARY),encoder=sha("m24/rule_scores.py"),smoke_queries_per_encoder=8,
                  server=client.info().version,params={},scores={})
    for k,v in options.items():
        report["params"][k] = None if v is None else v.model_dump(mode="json")
        recall = [len(set(a)&set(b))/10 for a,b in zip(out[k],out["exact"],strict=True)]
        report["scores"][k] = dict(overlap=float(np.mean(recall)),ms=np.percentile(ms[k],[50,95]).tolist())
    with Path("m24/native_search.npz").open("xb") as f:
        np.savez_compressed(f,**out,**{k+"_ms":v for k,v in ms.items()})
    report["receipt"] = sha("m24/native_search.npz")
    print(report["scores"])
    with Path("m24/native_search.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")


def main():
    if sha(BINARY)!="967ce05dac592ede582072f0c335f3c2d095dfe4dd21ab370b89d7d9158d6cc4":
        raise ValueError("server binary mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(STORAGE,root/"storage")
        http,grpc = port(),port()
        while grpc==http:
            grpc = port()
        env = dict(os.environ,QDRANT__STORAGE__STORAGE_PATH=str(root/"storage"),
            QDRANT__TELEMETRY_DISABLED="true",QDRANT__SERVICE__HOST="127.0.0.1",
            QDRANT__SERVICE__HTTP_PORT=str(http),QDRANT__SERVICE__GRPC_PORT=str(grpc))
        with (root/"log").open("w") as log:
            proc = subprocess.Popen([str(BINARY)],cwd=root,env=env,stdout=log,stderr=log)
        try:
            for _ in range(100):
                try:
                    with urlopen(f"http://127.0.0.1:{http}/readyz",timeout=1):
                        break
                except OSError:
                    time.sleep(.2)
            else:
                raise RuntimeError((root/"log").read_text()[-1200:])
            client = QdrantClient(host="127.0.0.1",port=http,grpc_port=grpc,prefer_grpc=True,timeout=30)
            try:
                measure(client)
            finally:
                client.close()
        finally:
            proc.terminate()
            proc.wait(timeout=20)


if __name__=="__main__":
    main()
