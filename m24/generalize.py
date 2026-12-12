"""G1. Disable only selected inference paths on the locked development model."""
from pathlib import Path
import copy
import sys
import time
import numpy as np
from fastzero import LocalTextEmbedding,Terms,Assets,FIELDS,SIDE,N
from fastzero_test import checked,sources
from public_words import read,save,sha
import public_eval as ev

ROOT = Path("m24")
TAG = "generalize"
ARMS = ("plain","pieces","fallback","shared","lexical","full")


def frozen():
    r = read(ROOT/"d19.json")
    if checked()!=r["conversion"] or sources()!=r["scripts"] or sha(ROOT/"u57.npz")!=read(ROOT/"u57.json")["paired"]:
        raise ValueError("D19 identity")
    return LocalTextEmbedding().model._native


def variant(parent,disable_words=False,disable_fallback=False,**arrays):
    model = copy.copy(parent)
    model.arrays = a = dict(parent.arrays,**arrays)
    if disable_words:
        a["bucket"] = np.zeros_like(a["bucket"])
    if disable_fallback:
        a["mapping"] = np.full_like(a["mapping"],-1)
    for k,v in a.items():
        x = parent.arrays[k]
        if v.shape!=x.shape or v.dtype!=x.dtype or not v.flags.c_contiguous:
            raise ValueError(k)
    model.assets = Terms(Assets(*(a[k].ctypes.data for k in FIELDS),2),*(a[k].ctypes.data for k in SIDE))
    return model


def load(rec):
    base = frozen()
    no = variant(base,True)
    raw = variant(base,True,True)
    rec.update(script=sha(__file__),u57=sha(ROOT/"u57.json"),d19=sha(ROOT/"d19.json"),partitions={})
    def encode(task,texts,_):
        out = {k:[] for k in ARMS}
        mask = []
        for text in texts:
            x,ids,_,_,u = raw.encode(text,True)
            y,yy,_,_,v = no.encode(text,True)
            z,zz,_,_,w = base.encode(text,True)
            hit = any(i>=N for i in zz)
            if ids!=yy or ids!=base.tok.encode(text).ids:
                raise ValueError("piece segmentation")
            if not hit and (z.tobytes()!=y.tobytes() or v.tobytes()!=w.tobytes()):
                raise ValueError("miss equivalence")
            mask.append(hit)
            for name,row in zip(ARMS,(u,x,v,y,w,z),strict=True):
                out[name].append(row)
        rec["partitions"][task] = dict(n=len(mask),hits=sum(mask),bits=np.packbits(mask).tobytes().hex())
        return {k:np.stack(v) for k,v in out.items()}
    return encode


def slices(tag):
    ev.verify(tag)
    ref = read(ROOT/(tag+".json"))
    groups = read(ROOT/"generalize.json")["partitions"]
    names = list(ref["tasks"]["squad"]["ndcg"])
    weight = 1/np.log2(np.arange(2,12))
    result = {}
    with np.load(ROOT/(tag+".npz")) as f,np.load(ROOT/"u57.npz") as old:
        for t in ev.TASKS:
            _,_,c = ev.receipt(t)
            np.testing.assert_array_equal(f[t+"_full"],old[t+"_terms2"])
            point = []
            for k in names:
                p = c["v1"] if k=="v1" else f[t+"_"+k]
                point.append(np.unpackbits(p,axis=1)[:,:10]@weight/weight.cumsum()[c["ideal_count"].astype(int)-1])
            hit = np.unpackbits(np.frombuffer(bytes.fromhex(groups[t]["bits"]),dtype="u1"))[:len(point[0])].astype(bool)
            if len(hit)!=groups[t]["n"] or hit.sum()!=groups[t]["hits"]:
                raise ValueError("mask")
            delta = np.column_stack(point)-point[0][:,None]
            result[t] = {k:dict(n=int(m.sum()),gain=dict(zip(names,delta[m].mean(0).tolist(),strict=True)))
                         for k,m in (("hit",hit),("miss",~hit))}
    for k in ("hit","miss"):
        print(k,[(t,result[t][k]["n"]) for t in ev.TASKS])
        print(dict(zip(names,np.round(np.mean([list(result[t][k]["gain"].values()) for t in ev.TASKS],axis=0),6).tolist())))
    return result


if __name__=="__main__":
    if not sys.argv[1:]:
        ev.evaluate(TAG,load,[(a,"v1") for a in ARMS]+[("full","shared"),("shared","pieces"),
                  ("shared","fallback"),("full","lexical"),("fallback","plain"),("pieces","plain")])
    r = slices(TAG)
    dest = ROOT/"generalize_groups.json"
    if dest.exists():
        if read(dest)!=r:
            raise ValueError("slices")
    else:
        save(dest,r)
