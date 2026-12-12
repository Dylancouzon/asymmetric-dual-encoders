"""U36. End-to-end quality with eight context anchors, using packed values."""
import json
from pathlib import Path
import numpy as np

from anchors import START,N,WORDS,OUT,unpack,sha
from dict_inputs import split
from directions import norm
from prepare import REV
from probe_scores import evaluate
from screen import TASKS
from universal import base,MODEL,TOK
from word_check import Frozen

ARMS = ("one","closest","average","pieces")


def read():
    p = OUT/"anchor_job.json"
    job = json.loads(p.read_text())
    report = json.loads((OUT/"anchor_receipt.json").read_text())
    if (job["script"]!=sha("m24/anchors.py") or job["teacher"]!=sha("m7src/teacher.py")
        or job["helper"]!=sha("m24/dict_worker.py") or job["rev"]!=REV
        or job["v1"]!=MODEL or job["tokenizer"]!=TOK or report["job"]!=sha(p)
        or report["out"]!=sha(OUT/"anchor_out.npz") or report["agreement"]<.999
        or report["prefix"]!=json.loads(Path("m24/u28.json").read_text())["worker"]["prefix"]
        or len(report["files"])!=16):
        raise ValueError("input")
    return job,report


def load(rec):
    job,report = read()
    f = Frozen()
    anchors = np.asarray(job["anchors"])
    if [f.orig.token_to_id(w) for w in WORDS]!=anchors.tolist():
        raise ValueError("anchors")
    rec.update(script=sha(__file__),u30=sha("m24/u30.json"),composition=sha("m24/word_check.py"),
               grouping=sha("m24/dict_inputs.py"),job=job,worker=report,coverage={},
               bytes=(OUT/"anchor_out.npz").stat().st_size)
    w = base()
    reps = norm(w[anchors])
    best = (norm(w)@reps.T).argmax(1)
    np.testing.assert_array_equal(best[anchors],np.arange(8))
    cont = [f.orig.id_to_token(k).startswith("##") for k in range(N)]
    loc = anchors-START
    tables = np.empty((2,8,N-START,1024),"f")
    with np.load(OUT/"anchor_out.npz") as data:
        for j in range(8):
            for side in range(2):
                name = f"probe{j}_{side}"
                tables[side,j] = unpack(data[name+"_q"],data[name+"_s"])
    left,right = tables
    core = left[:,loc].transpose(1,0,2)
    # Across batches fp16 rounding can change a nibble. Use the left version in both positions.
    dev = np.linalg.norm(core-right[:,loc],axis=2)
    rec["max_cross_error"] = float(dev.max())
    if dev.max()>.1:
        raise ValueError("shared anchors")
    right[:,loc] = core
    avg = tables.mean(1)
    offset = core.mean((0,1))
    def encode(task,texts,z):
        orig,_,x,c,d,l = f.components(texts)
        init = f.finish(x,c,d,l)
        changed = (d!=0).any(1)
        raw = x.copy()
        raw[changed] = norm(x[changed]+d[changed]/l[changed])
        raw += c
        np.testing.assert_array_equal(norm(raw),init)
        delta = np.zeros((4,len(z),1024),"f")
        meta = dict(edges=0,eligible=0,single=0,checked=0)
        for i,bag in enumerate(orig):
            words = split(bag,cont)
            values = []
            for g in words:
                if min(g)<START or max(g)>=N:
                    values.append(None)
                elif len(g)==1:
                    values.append((best[g[0]],g[0]-START))
                else:
                    k,n = np.unique(g,return_counts=True)
                    r = np.sqrt(n.astype("f"))@w[k]
                    values.append((int((reps@r).argmax()),np.asarray(g)-START))
            for a,b in zip(values,values[1:]):
                meta["edges"] += 1
                if a is None or b is None:
                    continue
                meta["eligible"] += 1
                u,h = a
                v,k = b
                la = left[v,h]
                rb = right[u,k]
                if np.ndim(h)+np.ndim(k)==0:
                    meta["single"] += 1
                    delta[0,i] += left[0,h]+right[0,k]-core[0,0]
                    delta[1,i] += la+rb-core[u,v]
                    m = avg[0,h]+avg[1,k]-offset
                    delta[2,i] += m
                    if meta["checked"]<32:
                        expected = np.mean([left[s,h]+right[r,k]-core[r,s]
                                            for r in range(8) for s in range(8)],axis=0)
                        np.testing.assert_allclose(m,expected,atol=1.e-6)
                        meta["checked"] += 1
                pa = la if la.ndim==1 else la.mean(0)
                pb = rb if rb.ndim==1 else rb.mean(0)
                delta[3,i] += pa+pb-core[u,v]
            delta[:,i] /= 2*np.sqrt(max(1,len(words)-1))
        rec["coverage"][task] = meta
        return dict(ends=init,**{k:norm(raw+v) for k,v in zip(ARMS,delta,strict=True)})
    return encode


if __name__=="__main__":
    evaluate("u36",load,[(a,b) for a in ARMS for b in ("ends","v1")]+
             [("closest","one"),("average","closest"),("pieces","closest")])
    with np.load("m24/u36.npz") as new,np.load("m24/u30.npz") as ref:
        for task in TASKS:
            np.testing.assert_array_equal(new[task+"_ends"],ref[task+"_ends"])
