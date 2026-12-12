"""G18. Check exact vectors and hit flags, memory and the matched G14 timing cells."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from public_words import read,save,sha
from compact_zero import CompactEmbedding,LOCK
import generalize as g
import wide_cost as cost
import row_test as mem
import public_eval as ev
import long_docs as docs

ROOT = Path("m24")
FILE = ROOT/"compact_speed.json"
CHECK = ROOT/"compact_check.json"
CELLS = [(("compact" if k=="wide" else k),n,h) for k,n,h in cost.CELLS]
t = cost.t


def sources():
    return cost.sources()|{p:sha(ROOT/p) for p in ("wide_cost.py","compact_check.py","compact_zero.py",
             "compact_build.json","shared_row.json","generalize.json","generalize.py")}


def loader(name):
    if name=="compact":
        obj = CompactEmbedding()
        return lambda s: next(obj.query_embed(s))
    return cost.original_loader(name)


def cohorts():
    anchor = read(ROOT/"generalize.json")
    comp = read(ROOT/"shared_row.json")
    result = {}
    w = 1/np.log2(np.arange(2,12))
    for tag,r in (("generalize",anchor),("shared_row",comp)):
        if sha(ROOT/(tag+".npz"))!=r["paired"]:
            raise ValueError("comparison")
    with np.load(ROOT/"shared_row.npz") as f:
        for task in ev.TASKS:
            _,_,ctl = ev.receipt(task)
            mask = anchor["partitions"][task]
            hit = np.unpackbits(np.frombuffer(bytes.fromhex(mask["bits"]),"u1"))[:mask["n"]].astype(bool)
            def score(key):
                p = ctl["v1"] if key=="v1" else f[task+"_"+key]
                return (np.unpackbits(p,axis=1)[:,:10]@w)/w.cumsum()[ctl["ideal_count"].astype(int)-1]
            result[task] = {}
            for k,m in (("hit",hit),("miss",~hit)):
                diff = score("single")-score("full")
                result[task][k] = dict(n=int(m.sum()),full=float(diff[m].mean()),
                                       v1=float((score("single")-score("v1"))[m].mean()))
                if k=="miss" and diff[m].any():
                    raise ValueError("unexpected change")
    return result


def test():
    start = time.monotonic()
    parent = g.frozen()
    a = parent.arrays
    ref = g.variant(parent,residual=np.zeros_like(a["residual"]),alpha=np.ones_like(a["alpha"]))
    compact = loader("compact")
    rec = dict(sources=sources(),cohorts=cohorts(),digests={},memory=[])
    panels,_ = cost.panels()
    cases = {}
    with np.load(ROOT/"shared_row.npz") as flags:
        for k in ev.TASKS:
            d,texts,_,gold,meta = ev.load_task(k)
            if ev.receipt(k)[1]!=meta:
                raise ValueError("order")
            x = np.stack([compact(s) for s in texts])
            y = np.stack([ref.encode(s) for s in texts])
            np.testing.assert_array_equal(x,y)
            ranks = np.packbits(ev.exact(x,d,gold)[0],axis=1)
            np.testing.assert_array_equal(ranks,flags[k+"_single"])
            rec["digests"][k] = hashlib.sha256(x).hexdigest()
            cases[k] = texts
            print(k,"vectors and ranks",time.monotonic()-start,flush=True)
    cases["long"] = panels["long"]
    edge = ["","a","café","東京","!?","x"*200," ".join(["computer"]*513),
            " ".join(parent.tok.id_to_token(i) for i in range(2200,2700))]
    seq = panels["long"]+edge+panels["normal"]
    with ThreadPoolExecutor(4) as pool:
        for s,x in zip(seq,pool.map(compact,seq),strict=True):
            np.testing.assert_array_equal(x,ref.encode(s))
    rec["concurrency"] = len(seq)
    rec["digests"]["long"] = hashlib.sha256(np.stack([ref.encode(s) for s in panels["long"]])).hexdigest()
    payload = json.dumps([panels["normal"],cases])
    for _ in range(3):
        r = json.loads(subprocess.check_output([sys.executable,__file__,"rss"],input=payload,text=True,timeout=45))
        if r["streams"]!=rec["digests"]:
            raise ValueError("stream")
        rec["memory"].append(r)
        print("RSS", (r["end"]["rss"]-r["before"]["rss"])/1e6,flush=True)
    rec["seconds"] = time.monotonic()-start
    if rec["seconds"]>180:
        raise TimeoutError("check")
    save(CHECK,rec)


def verify(r):
    if (r["check"]!=sha(CHECK) or read(CHECK)["sources"]!=sources() or r["cells"]!=list(map(list,CELLS))
        or read(CHECK)["cohorts"]!=cohorts()):
        raise ValueError("provenance")
    for key,n in zip(cost.PANEL,(512,204),strict=True):
        p = ROOT/("compact_speed_"+key+".npz")
        if r[key]["raw"]!=sha(p) or r[key]["digest"]!=read(ROOT/"wide_cost.json")[key]["digest"]:
            raise ValueError("identity")
        with np.load(p) as cur,np.load(ROOT/("wide_cost_"+key+".npz")) as old:
            for k in ("order","indexes"):
                np.testing.assert_array_equal(cur[k],old[k])
            raw = cur["raw"]
            if raw.shape!=(4,8,n,3) or (np.diff(raw,axis=3)<=0).any():
                raise ValueError("clock")
            for j,cell in enumerate(CELLS):
                x,b,y = raw[:,j].transpose(2,0,1)
                m = r[key]["metrics"]["_".join(map(str,cell))]
                for k,d in (("ms",y-x),("encode_ms",b-x)):
                    np.testing.assert_allclose(m[k],np.quantile(d,[.5,.95])/1e6,atol=1.e-10,rtol=0)
                np.testing.assert_allclose(m["passes_ms"],np.quantile(y-x,[.5,.95],axis=1).T/1e6)
                np.testing.assert_allclose(m["queries_s"],4*n*1e9/(y.max(1)-x.min(1)).sum())
                print(key,cell,np.round(m["ms"],4),np.round(m["encode_ms"],4))


def timing():
    start = time.monotonic()
    if read(CHECK)["sources"]!=sources():
        raise ValueError("check changed")
    panels,prior = cost.panels()
    rec = dict(check=sha(CHECK),cells=list(map(list,CELLS)),graph=prior["graph"],params=prior["params"],
               server=prior["server"],client=prior["client"],qdrant=prior["qdrant"])
    t.loader = loader
    t.KINDS = ("v1","mapped_v1","compact")
    t.CELLS = t.h.CELLS = CELLS
    def samples(client):
        for k,seq in panels.items():
            t.FILE = ROOT/("compact_speed_"+k+".json")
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
        mem.loader = loader
        mem.memory("compact")
    elif sys.argv[1]=="check":
        test()
    elif sys.argv[1]=="timing":
        timing()
    elif sys.argv[1]=="verify":
        verify(read(FILE))
