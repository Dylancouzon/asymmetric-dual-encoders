"""Interleaved, single-query, text-to-result timings on a copy of the existing Qdrant graph."""
import hashlib
import json
from pathlib import Path
import time
import sys
import numpy as np
import native_search as native
from qdrant_client import models as m
from compare import SEED
from directions import norm
from rule_scores import models
from rules import flatten,predict
from screen import TASKS,TextEmbedding,load_task,static
from universal import ROOT,sha
from word_repeat import digest


def init():
    _,trees,fe,tok = models()
    receipts = {tag:json.loads(Path("m24/"+tag+".json").read_text()) for tag in ("u16","u18","u19")}
    expected = {"wp64":receipts["u19"]["bundles"]["wp64"],"union":receipts["u16"]["bundles"]["union"]["files"],
                "compiled":receipts["u18"]["models"]["compiled"]}
    enc = {"v1":fe}
    for name,files in expected.items():
        path = ROOT/"compiled_rules/compiled" if name=="compiled" else ROOT/"words"/name
        if digest(path)!=files or sha(static.__file__)!=receipts["u19"]["fastembed"]:
            raise ValueError("model")
        enc[name] = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(path.resolve()),local_files_only=True)
    def encode(name,s):
        v = next(enc[name.removesuffix("_rules")].query_embed(s))
        if name.endswith("_rules"):
            v = norm(v+predict(trees["correction"],*flatten([tok.encode(s).ids]))[0])
        return v
    return encode


def measure(client):
    before = native.snapshot(client)
    if before["indexed"]!=57638 or before["size"]!=57638 or before["status"]!="green":
        raise ValueError("index readiness")
    encode = init()
    names = ["v1","wp64","union","compiled","wp64_rules","union_rules"]
    settings = [(None,10),(m.SearchParams(hnsw_ef=64,quantization=m.QuantizationSearchParams(
        rescore=True,oversampling=2.)),10)]
    for k in (10,100):
        settings.append((m.SearchParams(hnsw_ef=256,quantization=m.QuantizationSearchParams(
            rescore=True,oversampling=4.)),k))
    texts = []
    for task in TASKS:
        q = load_task(task)[1]
        texts.extend(q[i] for i in np.random.default_rng(SEED).permutation(len(q))[:128])
    def one(a,b,s):
        params,k = settings[b]
        start = time.perf_counter_ns()
        v = encode(names[a],s)
        mid = time.perf_counter_ns()
        r = client.query_points(native.NAME,query=v.tolist(),using="dense",limit=k,search_params=params,
                                with_vectors=False,with_payload=False)
        hits = [(p.id,p.score) for p in r.points]
        stop = time.perf_counter_ns()
        if len({h[0] for h in hits})!=k or not all(np.isfinite(v)):
            raise ValueError("invalid")
        return mid-start,stop-start
    rng = np.random.default_rng(SEED)
    count = len(settings)*len(names)
    order = np.empty((2,len(texts),count),dtype="i4")
    raw = np.empty((2,len(texts),len(names),len(settings),2),"i8")
    for s in texts[::32]:
        for arm in rng.permutation(count):
            one(*divmod(arm,len(settings)),s)
    print("warm",flush=True)
    for rep in range(2):
        for j,i in enumerate(rng.permutation(len(texts))):
            order[rep,j] = i*count+rng.permutation(count)
            for idx in order[rep,j]:
                a,b = divmod(idx%count,len(settings))
                raw[rep,i,a,b] = one(a,b,texts[i])
            if j%128==0:
                print(rep,j,flush=True)
    after = native.snapshot(client)
    if before!=after:
        raise ValueError("changed collection")
    report = dict(label="Exploratory laptop loopback, concurrency one, latency only. No external reranker.",
                  n=len(texts),passes=2,seed=SEED,script=sha(__file__),runner=sha("m24/native_search.py"),
                  graph=before,server=client.info().version,binary=sha(native.BINARY),fastembed=sha(static.__file__),
                  models={t:sha("m24/"+t+".json") for t in ["u7","u16","u18","u19"]},
                  panel=hashlib.sha256(json.dumps(texts).encode()).hexdigest(),encoders=names,
                  settings=[dict(limit=k,params=p.model_dump(mode="json") if p else None) for p,k in settings],
                  axes="pass, query, encoder, setting, [encoding_ns,total_ns]",results={})
    for j,name in enumerate(names):
        report["results"][name] = []
        for i in range(len(settings)):
            ms = raw[:,:,j,i,1]/1.e6
            ref = raw[:,:,0,i,1]/1.e6
            per = lambda x: np.percentile(x,[50,95])
            report["results"][name].append(dict(ms=per(ms).tolist(),ratio=(per(ms)/per(ref)).tolist(),
                paired_delta_ms=float(np.median(ms-ref)),passes_ms=[per(p).tolist() for p in ms],
                encode_us=per(raw[:,:,j,i,0]/1.e3).tolist()))
        print(name,np.round([v["ms"] for v in report["results"][name]],4).tolist())
    with open("m24/e2e.npz","xb") as f:
        np.savez_compressed(f,ns=raw,order=order)
    report["paired"] = sha("m24/e2e.npz")
    with open("m24/e2e.json","x") as f:
        json.dump(report,f,indent=2)


def exact_compact(rec):
    rec.update(script=sha(__file__),parent=sha("m24/u19.json"))
    encode = init()
    def batch(task,texts,z):
        return {k:np.stack([encode(k,s) for s in texts]) for k in ("wp64","wp64_rules","union_rules")}
    return batch


if __name__=="__main__":
    if sys.argv[1]=="timing":
        native.measure = measure
        native.main()
    elif sys.argv[1]=="quality":
        from probe_scores import evaluate
        evaluate("compact_rule",exact_compact,[("wp64_rules","v1"),("wp64_rules","wp64"),
                                               ("wp64_rules","union_rules")])
        with np.load("m24/u19.npz") as a,np.load("m24/u16.npz") as b,np.load("m24/compact_rule.npz") as c:
            for task in TASKS:
                for f,tag in [(a,"wp64"),(b,"union_rules")]:
                    np.testing.assert_array_equal(f[task+"_"+tag],c[task+"_"+tag])
