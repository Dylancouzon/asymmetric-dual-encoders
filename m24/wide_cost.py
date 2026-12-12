"""G14. Exact G7 parity and warm end-to-end measurements on two query panels."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
import fastzero_timing as t
import row_io as io
import row_test as memory
import long_input as g7
import long_docs as docs
from generalize import frozen
from public_words import read,save,sha

ROOT = Path("m24")
OUT = Path("work/m24/wide_cost")
LIB = OUT/"wide.dylib"
FILE = ROOT/"wide_cost.json"
CHECK = ROOT/"wide_memory.json"
CELLS = list(itertools.product(("v1","wide"),(1,4),(10,100)))
PANEL = ("normal","long")


def build():
    OUT.mkdir(mode=0o700,exist_ok=True)
    orig = io.OUT/"slots.cpp"
    prior = read(ROOT/"row_slots.json")
    if sha(orig)!=prior["build"]["compiled"]:
        raise ValueError("S4")
    s = orig.read_text()
    for old,new in [
        ("limit=32,","limit=80,"),
        ("alignas(64) float a[limit]","alignas(64) static thread_local float a[limit]"),
        ("float ga[limit]","static thread_local float ga[limit]"),
        ("if(m->lex.bits!=2)","if(x || c || base || seg || m->lex.bits!=2)")]:
        if s.count(old)!=1:
            raise ValueError(old)
        s = s.replace(old,new)
    cpp = OUT/"wide.cpp"
    cpp.write_text(s)
    subprocess.run(io.FLAGS+[str(cpp),"-o",str(LIB)],check=True)
    return dict(parent=sha(orig),cpp=sha(cpp),lib=sha(LIB),flags=io.FLAGS)


def loader(name):
    if name!="wide":
        return original_loader(name)
    io.DYLIB = LIB
    obj = io.RowEmbedding()
    return lambda s:next(obj.query_embed(s))


original_loader = t.loader


def panels():
    normal,prior = t.panel()
    long = [s for task in docs.PINS for s in docs.data(task)[2]]
    if len(long)!=204 or len(normal)!=512:
        raise ValueError("panel")
    return dict(normal=normal,long=long),prior


def sources():
    paths = ("wide_cost.py","row_slots.json","row_io.py","row_test.py","long_input.py","long_docs.py",
             "fastzero_timing.py","native_timing.py","u57_speed.json","d19.json")
    return {k:sha(ROOT/k) for k in paths}


def preflight():
    rec = dict(build=build(),sources=sources(),digests={},memory=[])
    texts,_ = panels()
    cases = {k:list(t.h.load_task(k)[1]) for k in t.h.TASKS}
    cases["long"] = texts["long"]
    with tempfile.TemporaryDirectory() as tmp:
        parent = frozen()
        target = g7.extend(parent,Path(tmp),{})
        reader = loader("wide")
        for k,seq in cases.items():
            h = hashlib.sha256()
            for s in seq:
                v = reader(s)
                if not np.array_equal(v,target.encode(s)):
                    raise ValueError("vector parity")
                h.update(v)
            rec["digests"][k] = h.hexdigest()
            print(k,len(seq),"equal",flush=True)
        with ThreadPoolExecutor(4) as pool:
            for s,x in zip(cases["long"],pool.map(reader,cases["long"]),strict=True):
                np.testing.assert_array_equal(x,target.encode(s))
    payload = json.dumps([texts["normal"],cases])
    for i in range(3):
        r = json.loads(subprocess.check_output([sys.executable,__file__,"rss"],input=payload,text=True,timeout=45))
        if r["streams"]!=rec["digests"]:
            raise ValueError("memory parity")
        rec["memory"].append(r)
        print("MB",(r["end"]["rss"]-r["before"]["rss"])/1e6,flush=True)
    save(CHECK,rec)


def verify(rec):
    if rec["check"]!=sha(CHECK) or read(CHECK)["sources"]!=sources() or rec["cells"]!=list(map(list,CELLS)):
        raise ValueError("versions")
    for key,n in zip(PANEL,(512,204),strict=True):
        path = ROOT/("wide_cost_"+key+".npz")
        p = rec[key]
        if sha(path)!=p["raw"]:
            raise ValueError("clock receipt")
        with np.load(path) as bucket:
            a = bucket["raw"]
            if a.shape!=(4,len(CELLS),n,3) or (np.diff(a,axis=3)<=0).any():
                raise ValueError("samples")
            for name,l in (("order",len(CELLS)),("indexes",n)):
                if not np.all(np.sort(bucket[name],axis=1)==np.arange(l)):
                    raise ValueError("randomization")
            for j,cell in enumerate(CELLS):
                x,b,y = a[:,j].transpose(2,0,1)
                m = p["metrics"]["_".join(map(str,cell))]
                for k,d in (("ms",y-x),("encode_ms",b-x)):
                    np.testing.assert_allclose(m[k],np.quantile(d,[.5,.95])/1e6,atol=1.e-10,rtol=0)
                np.testing.assert_allclose(m["passes_ms"],np.quantile(y-x,[.5,.95],axis=1).T/1e6)
                np.testing.assert_allclose(m["queries_s"],4*n*1e9/(y.max(1)-x.min(1)).sum())
                print(key,cell,np.round(m["ms"],4),np.round(m["encode_ms"],4))


def measure():
    start = time.monotonic()
    chk = read(CHECK)
    if sources()!=chk["sources"] or sha(LIB)!=chk["build"]["lib"]:
        raise ValueError("preflight")
    texts,prior = panels()
    rec = dict(check=sha(CHECK),cells=list(map(list,CELLS)),graph=prior["graph"],params=prior["params"],
               server=prior["server"],client=prior["client"],qdrant=prior["qdrant"])
    t.loader = loader
    t.KINDS = ("v1","mapped_v1","wide")
    t.CELLS = t.h.CELLS = CELLS
    def samples(client):
        for k,seq in texts.items():
            t.FILE = ROOT/("wide_cost_"+k+".json")
            t.st.update(texts=seq,prior=prior)
            t.samples(client)
            rec[k] = dict(digest=docs.digest(seq),raw=sha(t.FILE.with_suffix(".npz")),metrics=t.st["metrics"])
    t.h.measure = samples
    t.h.main()
    rec["seconds"] = time.monotonic()-start
    verify(rec)
    save(FILE,rec)


if __name__=="__main__":
    if sys.argv[1]=="rss":
        memory.loader = loader
        memory.memory("wide")
    elif sys.argv[1]=="check":
        preflight()
    elif sys.argv[1]=="timing":
        measure()
    elif sys.argv[1]=="verify":
        verify(read(FILE))
