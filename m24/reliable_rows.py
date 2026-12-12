"""U38. Estimate the transferable part of raw-sum errors from repeated sampling."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.numpy import load_file
from scipy.sparse import csr_matrix

from directions import norm
from probe_scores import evaluate
from rank_loss import compact_design
from screen import TASKS,TextEmbedding
from wide import sha
from wide_repeat import FIRST,OUT as SECOND,source
from word_check import Frozen
from word_repeat import digest
import wide_scores

OUT = FIRST.parent/"signal"
ARMS = ("signal_first","signal_second","signal_both")
CONTROLS = ("diagonal","second","mean")


def check():
    for n in (8,12):
        x = np.random.default_rng(n).normal(size=(n,16))
        x -= x.mean(0)
        s = np.array(list(itertools.combinations(range(n),4)))
        a = np.eye(n)[s].sum(1)
        p = (n-1)/(n-4)
        f = np.sin(a@x)
        f -= f.mean(0)
        est = p*(a.T@f)/a.sum(0)[:,None]
        np.testing.assert_allclose(a@est,a@np.linalg.lstsq(a,f,rcond=None)[0],atol=1.e-12)
        np.testing.assert_allclose(p*(a.T@(a@x))/a.sum(0)[:,None],x,atol=1.e-12)
    print("conditional expectation matches least squares",flush=True)


def raw(root,m):
    if m["worker"]["out"]!=sha(root/"wide_out.npy") or m["job"]["raw"]!=sha(root/"raw.npy"):
        raise ValueError("training")
    a = np.load(root/"wide_out.npy")
    a -= np.load(root/"raw.npy",mmap_mode="r")
    return a


def scales(a,b,idx,d):
    n = len(a)
    k = (n-1)/(n-4)
    single,both = np.zeros(n,"f"),np.zeros(n,"f")
    rec = {}
    for ext,supported in itertools.product((False,True),repeat=2):
        mask = ((idx>=30522)==ext)&((d>0)==supported)
        where = np.flatnonzero(mask)
        if not len(where):
            continue
        dot,total = 0.,0.
        for start in range(0,len(where),2048):
            i = where[start:start+2048]
            x,y = a[i],b[i]
            dot += (x*y).sum(dtype="d")
            total += .5*((x*x).sum(dtype="d")+(y*y).sum(dtype="d"))
        ratio = np.clip(dot/total,0.,1.)
        single[where] = k*ratio
        both[where] = k*2*ratio/(1+ratio)
        rec[f"extra_{ext}_supported_{supported}"] = dict(n=len(where),dot=dot,power=total,
              attenuation=float(ratio),single=float(single[where[0]]),both=float(both[where[0]]))
    return single,both,rec


def fit(frozen,rec):
    check()
    first = source()
    second = json.loads(Path("m24/u33_repeat.json").read_text())
    if (second["u33"]!=sha("m24/u33.json") or sha("m24/u33_repeat.npz")!=second["paired"]
        or second["script"]!=sha("m24/wide_repeat.py") or second["job"]["data"]!=sha(SECOND/"wide_inputs.npz")
        or first["job"]["n"]!=4*first["job"]["groups"] or second["job"]["n"]!=4*second["job"]["groups"]
        or digest(FIRST/"diagonal")!=first["artifacts"]["diagonal"]
        or digest(SECOND/"second")!=second["artifacts"]["second"]):
        raise ValueError("parent")
    with np.load(FIRST/"wide_inputs.npz") as f,np.load(SECOND/"wide_inputs.npz") as g:
        idx = f["idx"]
        np.testing.assert_array_equal(idx,g["idx"])
    with np.load(FIRST/"penalty.npz") as f:
        active = f["active"]
        d = np.zeros(len(idx),"f")
        d[active] = csr_matrix((f["data"],f["indices"],f["indptr"]),shape=(len(active),len(active))).diagonal()
    a,b = raw(FIRST,first),raw(SECOND,second)
    one,two,info = scales(a,b,idx,d)
    rec.update(script=sha(__file__),repeat=sha("m24/u33_repeat.json"),estimates=info,
               scale=first["scale"],movement={},artifacts={})
    OUT.mkdir(exist_ok=False)
    def write(name,x,s):
        update = x*s/(1+d[:,None])
        wide_scores.export(name,idx,frozen.w,update,rec)
        print(name,rec["movement"][name],flush=True)
    previous = wide_scores.OUT
    wide_scores.OUT = OUT
    try:
        write(ARMS[0],a,one[:,None])
        write(ARMS[1],b,one[:,None])
        a += b
        del b
        a *= .5
        write(ARMS[2],a,two[:,None])
        write("mean",a,np.float32(first["scale"]))
    finally:
        wide_scores.OUT = previous


def load(rec):
    f = Frozen()
    fit(f,rec)
    paths = dict(diagonal=FIRST/"diagonal",second=SECOND/"second",**{k:OUT/k for k in rec["artifacts"]})
    def encode(task,texts,z):
        _,rows,x,c,delta,l = f.components(texts)
        out = dict(ends=f.finish(x,c,delta,l))
        design = compact_design(rows,len(f.w))
        used = np.unique(design.indices)
        a = design[:,used]
        for k,p in paths.items():
            # One bundle at a time on the laptop.
            table = load_file(p/"model.safetensors")
            r = a@(table["embeddings"][used]*table["weights"][used,None])
            del table
            fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(p.resolve()),local_files_only=True)
            v = np.stack(list(fe.query_embed(texts,batch_size=64)))
            del fe
            np.testing.assert_allclose(norm(r),v,atol=1.e-6)
            out[k] = f.finish(v,c,delta,np.linalg.norm(r,axis=1,keepdims=True))
        return out
    return encode


if __name__=="__main__":
    if sys.argv[1]=="check":
        check()
    elif sys.argv[1]=="score":
        evaluate("u38",load,[(a,b) for a in ARMS+("mean",) for b in ("ends","v1")]+
                 list(zip(ARMS,CONTROLS,strict=True))+[("mean","diagonal"),("signal_both","diagonal")])
        with np.load("m24/u38.npz") as new,np.load("m24/u33_repeat.npz") as ref:
            for task in TASKS:
                for k in ("ends","diagonal","second"):
                    np.testing.assert_array_equal(new[task+"_"+k],ref[task+"_"+k])
