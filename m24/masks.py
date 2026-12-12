"""U20. Exact compilation of the U7 correction, including packed-loopback benchmark."""
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np
import e2e
import native_search as native
from compare import SEED
from rule_scores import models
from rules import flatten,predict
from screen import TASKS,load_task,TextEmbedding
from universal import ROOT,sha
from word_repeat import digest
from directions import norm

OUT = ROOT/"masks"
LIB = ROOT/"masks.dylib"


def compile_model(model):
    bykey = [[] for _ in range(40794)]
    first,values = [],[]
    for j,tree in enumerate(model.reshape(4096,512)):
        first.append(len(values))
        def visit(i):
            k = int(tree[i]["test"])
            if k<0:
                values.append(tree[i]["value"])
                return
            if k>=len(bykey) or i>=256:
                raise ValueError("tree")
            lo = len(values)-first[-1]
            visit(2*i)
            hi = len(values)-first[-1]
            if hi>=128:
                raise ValueError("interval too large")
            bykey[k].append(j|(lo<<16)|(hi<<24))
            visit(2*i+1)
        visit(1)
        if len(values)-first[-1]>128:
            raise ValueError("too many leaves")
    offset = np.cumsum([0]+list(map(len,bykey)),dtype="u4")
    pieces = [offset,np.asarray([p for row in bykey for p in row],dtype="u4"),
              np.asarray(first,dtype="u4"),np.asarray(values,dtype="f")]
    with (OUT/"packed.npz").open("xb") as f:
        np.savez(f,*pieces)
    return pieces


def prepare():
    OUT.mkdir(exist_ok=False)
    info,trees,_,tok = models()
    model = trees["correction"]
    pieces = compile_model(model)
    lib = ct.CDLL(str(LIB.resolve()))
    fn = lib.apply_rules
    fn.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int]+[ct.c_void_p]*5
    fn.restype = None
    def packed(x,p):
        out = np.empty((len(p)-1,1024),"f")
        fn(x.ctypes.data,p.ctypes.data,len(out),*[a.ctypes.data for a in pieces],out.ctypes.data)
        return out
    rng = np.random.default_rng(SEED)
    tests = [[101,102],[101,101,102],[101,*([999]*510),102]]
    tests += [[101,*rng.integers(0,30522,int(n)).tolist(),102] for n in rng.integers(1,511,512)]
    m = dict(script=sha(__file__),cpp=sha("m24/masks.cpp"),library=sha(LIB),packed=sha(OUT/"packed.npz"),
             original=info["models"]["correction"],size=(OUT/"packed.npz").stat().st_size,verified={})
    def check(name,bags):
        x,p = flatten(bags)
        a,b = predict(model,x,p),packed(x,p)
        np.testing.assert_array_equal(a.view("u4"),b.view("u4"))
        m["verified"][name] = len(bags)
        print("match",name,len(bags),flush=True)
    check("synthetic",tests)
    for task in TASKS:
        check(task,[e.ids for e in tok.encode_batch_fast(load_task(task)[1])])
    return packed,m


def benchmark():
    packed,meta = prepare()
    def measure(client):
        before = native.snapshot(client)
        report = json.loads(Path("m24/e2e.json").read_text())
        if before!=report["graph"] or report["script"]!=sha("m24/e2e.py"):
            raise ValueError("graph")
        baseline = e2e.init()
        _,_,_,tok = models()
        enc = {name:TextEmbedding("Qdrant/constella-zero",specific_model_path=str((ROOT/"words"/name).resolve()),
                                  local_files_only=True) for name in ("wp64","union")}
        names = ["v1","wp64_rules","wp64_packed","union_rules","union_packed"]
        settings = [(None if item["params"] is None else native.m.SearchParams(**item["params"]),item["limit"])
                    for item in report["settings"]]
        def single(name,s):
            if not name.endswith("_packed"):
                return baseline(name,s)
            v = next(enc[name.split("_")[0]].query_embed(s))
            return norm(v+packed(*flatten([tok.encode(s).ids]))[0])
        texts = []
        for task in TASKS:
            q = load_task(task)[1]
            texts.extend(q[i] for i in np.random.default_rng(SEED).permutation(len(q))[:128])
        import hashlib
        if hashlib.sha256(json.dumps(texts).encode()).hexdigest()!=report["panel"]:
            raise ValueError("panel")
        for i in (1,3):
            for s in texts:
                np.testing.assert_array_equal(single(names[i],s),single(names[i+1],s))
        def one(a,b,s):
            params,k = settings[b]
            start = time.perf_counter_ns()
            v = single(names[a],s)
            mid = time.perf_counter_ns()
            r = client.query_points(native.NAME,query=v.tolist(),using="dense",limit=k,search_params=params,
                                    with_vectors=False,with_payload=False)
            hits = [(p.id,p.score) for p in r.points]
            stop = time.perf_counter_ns()
            if len(set(i for i,_ in hits))!=k or not np.isfinite(v).all():
                raise ValueError("hits")
            return mid-start,stop-start
        rng = np.random.default_rng(SEED)
        count = len(settings)*len(names)
        order = np.empty((2,len(texts),count),dtype="i4")
        raw = np.empty((2,len(texts),len(names),len(settings),2),"i8")
        for s in texts[::32]:
            for arm in rng.permutation(count):
                one(*divmod(arm,len(settings)),s)
        for rep in range(2):
            for j,i in enumerate(rng.permutation(len(texts))):
                order[rep,j] = i*count+rng.permutation(count)
                for idx in order[rep,j]:
                    a,b = divmod(idx%count,len(settings))
                    raw[rep,i,a,b] = one(a,b,texts[i])
                if j%128==0:
                    print(rep,j,flush=True)
        if before!=native.snapshot(client):
            raise ValueError("graph changed")
        meta.update(parent=sha("m24/e2e.json"),encoders=names,settings=report["settings"],n=len(texts),
                    server=client.info().version,results={},axes=report["axes"],passes=2,seed=SEED)
        for j,name in enumerate(names):
            meta["results"][name] = []
            for i in range(len(settings)):
                ms = raw[:,:,j,i,1]/1.e6
                ref = raw[:,:,0,i,1]/1.e6
                per = lambda x: np.percentile(x,[50,95])
                meta["results"][name].append(dict(ms=per(ms).tolist(),ratio=(per(ms)/per(ref)).tolist(),
                    paired_delta_ms=float(np.median(ms-ref)),passes_ms=[per(p).tolist() for p in ms],
                    encode_us=per(raw[:,:,j,i,0]/1.e3).tolist()))
            print(name,np.round([v["ms"] for v in meta["results"][name]],4).tolist())
        with open("m24/masks.npz","xb") as f:
            np.savez_compressed(f,ns=raw,order=order)
        meta["paired"] = sha("m24/masks.npz")
        with open("m24/masks.json","x") as f:
            json.dump(meta,f,indent=2)
    native.measure = measure
    native.main()


if __name__=="__main__":
    benchmark()
