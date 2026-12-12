"""G19. Compare the fixed compact adapter on three previously observed panels."""
from pathlib import Path
import sys
import numpy as np
import long_docs as src
import shop_edits as shop
from compact_zero import CompactEmbedding
from public_words import read, save, sha, STELLA
from fastzero_test import control
from screen import exact

ROOT = Path("m24")
FILE = ROOT/"compact_panels.json"
INPUTS = ("compact_panels.py","compact_zero.py","compact_build.json","compact_check.json",
          "long_docs.py","long_scores.json","shop_edits.py","shop_edits.json","screen.py")


def panels():
    meta,_,q,_,gold,parent = shop.cohort()
    path = shop.OUT
    r = read(shop.FILE)
    if (meta!=r["data"] or read(path/"done.json")!=r["encoder"] or
        sha(path/"input.json")!=r["encoder"]["input"] or r["encoder"]["model"]!=STELLA or
        sha(path/"vectors.npy")!=r["encoder"]["vectors"]):
        raise ValueError("shopping inputs")
    yield "shopping",q,np.load(path/"vectors.npy"),gold,parent,r
    for task in src.PINS:
        meta,_,q,gold = src.data(task)
        d,manifest = src.matrix(task,meta)
        r = read(ROOT/"long_scores.json")["tasks"][task]
        if manifest!=r["manifest"]:
            raise ValueError("long inputs")
        yield task,q,d,gold,parent,r


def report(rec):
    if (rec["sources"]!={k:sha(ROOT/k) for k in INPUTS} or
        list(rec["tasks"])!=["shopping",*src.PINS]):
        raise ValueError("identity")
    out = {}
    w = 1/np.log2(np.arange(2,12))
    rng = np.random.default_rng(20261212)
    for task,bits in rec["tasks"].items():
        r = read(shop.FILE) if task=="shopping" else read(ROOT/"long_scores.json")["tasks"][task]
        n = len(r["ideal"])
        scores = {}
        for k,data in (("v1",r["packed"]["v1"]),("full",r["packed"]["full"]),("compact",bits)):
            f = np.unpackbits(np.frombuffer(bytes.fromhex(data),dtype="u1")).reshape(n,16)
            if f[:,10:].any() or (f.sum(1)>r["ideal"]).any():
                raise ValueError("rank")
            scores[k] = (f[:,:10]@w)/w.cumsum()[np.array(r["ideal"])-1]
            if k!="compact":
                np.testing.assert_allclose(scores[k].mean(),r["means"][k],rtol=0,atol=1e-12)
        picks = rng.integers(n,size=(5000,n))
        t = out[task] = dict(n=n,means={k:float(v.mean()) for k,v in scores.items()})
        for k in ("v1","full"):
            d = scores["compact"]-scores[k]
            t["vs_"+k] = [float(d.mean()),*np.percentile(d[picks].mean(1),[2.5,97.5]).tolist()]
    return out


def run():
    v1,small = control(False),CompactEmbedding()
    rec = dict(label="Selected development panels only",sources={k:sha(ROOT/k) for k in INPUTS},tasks={})
    for task,q,d,gold,parent,r in panels():
        if r["ideal"]!=[min(len(g),10) for g in gold]:
            raise ValueError("ideal")
        for k,x in (("v1",list(v1.query_embed(q,batch_size=64))),
                    ("full",[parent.encode(s) for s in q]),
                    ("compact",list(small.query_embed(q,batch_size=64)))):
            x = np.stack(x)
            flags,_ = exact(x,d,gold)
            order = np.argsort(-(x@d.T),axis=1,kind="stable")[:,:10]
            np.testing.assert_array_equal(flags,[[j in g for j in row] for row,g in zip(order,gold,strict=True)])
            bits = np.packbits(flags,axis=1).tobytes().hex()
            if k=="compact":
                rec["tasks"][task] = bits
            elif bits!=r["packed"][k]:
                raise ValueError("control")
    rec["summary"] = report(rec)
    save(FILE,rec)


if __name__=="__main__":
    if len(sys.argv)==1:
        run()
    r = read(FILE)
    if r["summary"]!=report(r):
        raise ValueError("results")
    print(r["summary"])
