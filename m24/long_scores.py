"""G13. Exact descriptive comparisons on reduced long-question development tasks."""
import ctypes as ct
import tempfile
from pathlib import Path
import sys
import numpy as np
import long_docs as src
import long_input as g7
from fastzero_test import control
from public_words import read,save,sha
from public_encoder import normalized
from screen import exact
import generalize as g

ROOT = Path("m24")
FILE = ROOT/"long_scores.json"
ARMS = ("v1","full","wide","chunks","hybrid")
PAIRS = (("full","v1"),("wide","full"),("chunks","full"),("hybrid","full"),("hybrid","v1"))


def chunks(full,s):
    ids = full.tok.encode(s).ids[1:-1]
    cont = full.arrays["flags"]
    out = np.zeros(1024,"f")
    i = 0
    while i<len(ids):
        j = min(i+32,len(ids))
        if j<len(ids):
            while j>i and cont[ids[j]]&256:
                j-=1
            if j==i:
                j = i+32
        b = np.array([101,*ids[i:j],102],"i4")
        row = np.empty(1024,"f")
        n = full.run(ct.byref(full.assets),b.ctypes.data,len(b),row.ctypes.data,None,None,None,None)
        if n<=0 or n>34:
            raise ValueError("segment")
        out += (j-i)*row
        i = j
    return normalized(out)


def run(root):
    if sha(g7.__file__)!=read(ROOT/"long_input.json")["script"]:
        raise ValueError("G7")
    rec = dict(label="Development only. Reduced corpora with all positives.",source=sha(__file__),
               reader=sha(src.__file__),g7=sha(ROOT/"long_input.json"),tasks={})
    g7.bind({})
    full = g.frozen()
    wide = g7.extend(full,root,rec)
    baseline = control(False)
    for task in src.PINS:
        meta,docs,q,gold = src.data(task)
        d,manifest = src.matrix(task,meta)
        r = rec["tasks"][task] = dict(manifest=manifest,ideal=[min(10,len(v)) for v in gold],
                                        lengths=[],packed={},means={})
        arms = {k:[] for k in ARMS}
        arms["v1"] = list(baseline.query_embed(q,batch_size=64))
        for s in q:
            x,ids,*_ = full.encode(s,True)
            n = len(set(ids[1:-1]))
            r["lengths"].append(n)
            y = wide.encode(s)
            if (n<=32 or n>80) and not np.array_equal(x,y):
                raise ValueError("pass-through")
            z = chunks(full,s) if n>32 else x
            for k,v in zip(ARMS[1:],(x,y,z,y if n<=80 else z),strict=True):
                arms[k].append(v)
        for k,values in arms.items():
            x = np.stack(values)
            flags,scores = exact(x,d,gold)
            top = np.argsort(-(x@d.T),axis=1,kind="stable")[:,:10]
            for i,(row,expected) in enumerate(zip(top,flags,strict=True)):
                if [j in gold[i] for j in row]!=expected.tolist():
                    raise ValueError("ranks")
            r["packed"][k] = np.packbits(flags,axis=1).tobytes().hex()
            r["means"][k] = float(scores.mean())
        print(task,r["means"])
    return rec


def summary(rec):
    if (sha(__file__)!=rec["source"] or sha(src.__file__)!=rec["reader"] or
        rec["g7"]!=sha(ROOT/"long_input.json") or list(rec["tasks"])!=list(src.PINS)):
        raise ValueError("source")
    rng = np.random.default_rng(20261211)
    w = np.log(2)/np.log(np.arange(2,12))
    means,boots = [],[]
    out = {}
    for task,r in rec["tasks"].items():
        ideal = np.array(r["ideal"])
        sizes = np.array(r["lengths"])
        n = len(ideal)
        if r["manifest"]["data"]["queries"]!=n:
            raise ValueError("queries")
        values = {}
        for k in ARMS:
            flags = np.unpackbits(np.frombuffer(bytes.fromhex(r["packed"][k]),"u1")).reshape(n,16)
            if flags[:,10:].any() or (flags.sum(1)>ideal).any():
                raise ValueError("flags")
            values[k] = (flags[:,:10]*w).sum(1)/w.cumsum()[ideal-1]
            np.testing.assert_allclose(values[k].mean(),r["means"][k],atol=1.e-12,rtol=0)
        out[task] = {}
        for length,m in (("short",sizes<=32),("mid",(sizes>32)&(sizes<=80)),("long",sizes>80)):
            out[task][length] = dict(n=int(m.sum()),scores={k:float(v[m].mean()) for k,v in values.items()} if m.any() else {})
        delta = np.column_stack([values[a]-values[b] for a,b in PAIRS])
        means.append(delta.mean(0))
        boots.append(delta[rng.integers(n,size=(5000,n))].mean(1))
    ci = np.percentile(np.mean(boots,axis=0),[2.5,97.5],axis=0)
    out["changes"] = {a+" minus "+b:[float(np.mean(means,axis=0)[j]),*ci[:,j].tolist()] for j,(a,b) in enumerate(PAIRS)}
    return out


if __name__=="__main__":
    if len(sys.argv)==1:
        with tempfile.TemporaryDirectory() as tmp:
            rec = run(Path(tmp))
        rec["summary"] = summary(rec)
        save(FILE,rec)
    rec = read(FILE)
    if rec["summary"]!=summary(rec):
        raise ValueError("replay")
    print(rec["summary"]["changes"])
