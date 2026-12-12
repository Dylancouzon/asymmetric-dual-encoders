"""U22. Matched-movement direct smoothed log-rank and cross entropy on compact rows."""
import json
from pathlib import Path
import shutil
import time
import numpy as np
from safetensors.numpy import load_file,save_file
from scipy.special import expit, log_softmax
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

import listwise
from compare import SEED,bootstrap
from directions import norm
from omit_input import PARENT
from overlap import BANKS, flags,index
from probe_scores import evaluate
from rule_scores import models
from rules import flatten,predict
from screen import TextEmbedding,TASKS
from universal import ROOT,sha
from word_repeat import digest

OUT = ROOT/"u22"
TAGS = ("u5","u5b","u5c")
LOSSES = ("ce","rank")


def unit(x):
    length = np.linalg.norm(x,axis=1,keepdims=True)
    if not np.all(length>1.e-8):
        raise ValueError("length")
    return x/length,length


def back(g,q,r):
    return (g-(g*q).sum(1,keepdims=True)*q)/r


def gradient(method,a,x,y,docs,correction):
    z,l = unit(x@a)
    q,r = unit(z+correction)
    scores = q@docs.T
    i = np.arange(len(y))
    if method=="ce":
        logp = log_softmax(scores/.05,axis=1)
        loss = -logp[i,y].mean()
        g = np.exp(logp)
        g[i,y]-=1
        g /= .05
    elif method=="rank":
        p = expit((scores-scores[i,y,None])/.01)
        p[i,y] = 0
        v = 2+p.sum(1,keepdims=True)
        loss = (1-np.log(2.)/np.log(v)).mean()
        coeff = np.log(2.)/(v*np.log(v)**2)
        g = (p*(1-p)*coeff/.01).astype(scores.dtype)
        g[i,y] = -g.sum(1)
    else:
        raise ValueError("loss")
    return float(loss),x.T@back(back((g@docs)/len(y),q,r),z,l)


def check():
    rng = np.random.default_rng(SEED)
    a = rng.normal(size=(10,13))
    x = csr_matrix(rng.random((6,10)))
    y = np.array([2,1,3,4,0,6])
    d = norm(rng.normal(size=(9,13)))
    c = norm(rng.normal(size=(6,13)))*.25
    result = {}
    for key in LOSSES:
        _,g = gradient(key,a,x,y,d,c)
        est = np.zeros_like(g)
        for k in np.ndindex(a.shape):
            step = np.zeros_like(a)
            step[k]=1.e-5
            est[k] = (gradient(key,a+step,x,y,d,c)[0]-gradient(key,a-step,x,y,d,c)[0])/2.e-5
        if np.linalg.norm(g)<1.e-6:
            raise ValueError("trivial test")
        np.testing.assert_allclose(g,est,atol=1.e-8)
        result[key] = float(np.abs(g-est).max())
    return result


def compact_design(rows,width):
    ids = np.concatenate(rows)
    x = csr_matrix((np.ones(len(ids),"f"),ids,np.cumsum([0]+list(map(len,rows)))),shape=(len(rows),width))
    x.sum_duplicates()
    np.sqrt(x.data,out=x.data)
    return x


def export(path,quant,idx,rows):
    path.mkdir(exist_ok=False)
    item = {k:v.copy() for k,v in quant.items()}
    scales = np.maximum(np.max(np.abs(rows),axis=1),1.e-9)/127
    item["embeddings"][idx] = np.rint(rows/scales[:,None]).clip(-127,127).astype("i1")
    item["weights"][idx] = scales
    shutil.copyfile(PARENT/"tokenizer.json",path/"tokenizer.json")
    save_file(item,str(path/"model.safetensors"))
    return digest(path)


def inputs(tag,dev,tok,compact,tree,quant):
    keep,count = flags(tag,dev)
    check = json.loads(Path("m24/overlap.json").read_text())
    if count!=check["sets"][tag] or sha("m24/overlap.py")!=check["script"]:
        raise ValueError("train screen")
    listwise.BANK = ROOT/BANKS[tag]
    _,_,y,d,_ = listwise.load()
    allq = json.loads((listwise.BANK/"pairs.json").read_text())[0]
    texts = [q for q,k in zip(allq,keep,strict=True) if k]
    correction = predict(tree,*flatten([e.ids for e in tok.encode_batch_fast(texts)]))
    x = compact_design([e.ids for e in compact.encode_batch_fast(texts)],len(quant["weights"]))
    idx = np.unique(x.indices)
    a = quant["embeddings"][idx]*quant["weights"][idx,None]
    return idx,a,x[:,idx],y[keep],d,correction


def fit(tag,dev,tok,compact,tree,quant,record):
    idx,a,x,y,d,c = inputs(tag,dev,tok,compact,tree,quant)
    active = idx>=999
    frequency = np.asarray(x.power(2).sum(0)).ravel()
    pre = (active/np.sqrt(frequency))[:,None].astype("f")
    size = np.linalg.norm(a[active])
    maxrow = .10*np.linalg.norm(a,axis=1,keepdims=True)
    record.update(n=len(y),documents=len(d),active=int(active.sum()))
    updates = {}
    for method in LOSSES:
        b = a.copy()
        losses = []
        for _ in range(4):
            val,g = gradient(method,b,x,y,d,c)
            losses.append(val)
            g*=pre
            update = b-a-g*(.0125*size/np.linalg.norm(g))
            b = a+update*np.minimum(1,maxrow/np.maximum(np.linalg.norm(update,axis=1,keepdims=True),1.e-9))
        updates[method] = b-a
        record[method] = dict(loss=losses,initial_move=float(np.linalg.norm(b-a)/size))
    scale = min(np.linalg.norm(v) for v in updates.values())
    for method,delta in updates.items():
        rows = a+delta*(scale/np.linalg.norm(delta))
        if not np.isfinite(rows).all() or not np.array_equal(rows[~active],a[~active]):
            raise ValueError("rows")
        path = OUT/(tag+"_"+method)
        files = export(path,quant,idx[active],rows[active])
        after = load_file(path/"model.safetensors")
        drift = np.linalg.norm(after["embeddings"][idx]*after["weights"][idx,None]-a)/size
        record[method].update(export=files,move=float(np.linalg.norm(rows-a)/size),post_int8=float(drift))
        print(tag,method,record[method]["move"],record[method]["post_int8"],flush=True)


def load(rec):
    OUT.mkdir(exist_ok=False)
    rec.update(script=sha(__file__),gradient_errors=check(),u19=sha("m24/u19.json"),
               parent=sha("m24/compact_rule.json"),steps=4,banks={})
    print(rec["gradient_errors"],flush=True)
    if digest(PARENT)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]:
        raise ValueError("base")
    _,trees,_,tok = models()
    tree = trees["correction"]
    compact = Tokenizer.from_file(str(PARENT/"tokenizer.json"))
    compact.no_padding()
    compact.enable_truncation(max_length=512)
    quant = load_file(PARENT/"model.safetensors")
    dev = index()
    enc = {}
    def fe(p):
        return TextEmbedding("Qdrant/constella-zero",specific_model_path=str(p.resolve()),local_files_only=True)
    enc["wp64_rules"] = fe(PARENT)
    for tag in TAGS:
        start = time.monotonic()
        rec["banks"][tag] = {}
        fit(tag,dev,tok,compact,tree,quant,rec["banks"][tag])
        print(tag,"fit seconds",time.monotonic()-start,flush=True)
        for method in LOSSES:
            name = tag+"_"+method
            enc[name] = fe(OUT/name)
    def encode(task,texts,z):
        c = predict(tree,*flatten([e.ids for e in tok.encode_batch_fast(texts)]))
        return {a:norm(np.stack(list(e.query_embed(texts,batch_size=64)))+c) for a,e in enc.items()}
    return encode


def aggregate():
    record = json.loads(Path("m24/u22.json").read_text())
    if record["paired"]!=sha("m24/u22.npz") or record["script"]!=sha(__file__):
        raise ValueError("summary")
    reference = json.loads(Path("m24/compact_rule.json").read_text())
    if reference["paired"]!=sha("m24/compact_rule.npz"):
        raise ValueError("parent")
    rec = dict(script=sha(__file__),source=sha("m24/u22.json"),tasks={},seed=SEED)
    points,boots = [],[]
    names = ("ce_vs_parent","rank_vs_parent","rank_vs_ce","ce_vs_v1","rank_vs_v1")
    rng = np.random.default_rng(SEED)
    with np.load("m24/u22.npz") as p,np.load("m24/compact_rule.npz") as ctrl:
        for task in TASKS:
            key = task+"_"
            np.testing.assert_array_equal(p[key+"wp64_rules"],ctrl[key+"wp64_rules"])
            with np.load("m24/u1_"+("source" if task in ("esci","squad") else "forums")+".npz") as v1:
                ids = v1[key+"qids"].tolist()
                w = 1/np.log2(np.arange(2,12))
                ideal = w.cumsum()[v1[key+"ideal_count"]-1]
                def metric(a):
                    return np.unpackbits(a,axis=1)[:,:10]@w/ideal
                b = metric(v1[key+"v1"])
            parent = metric(p[key+"wp64_rules"])
            ce,rank = [np.mean([metric(p[key+tag+"_"+method]) for tag in TAGS],axis=0) for method in LOSSES]
            matrix = np.column_stack([ce-parent,rank-parent,rank-ce,ce-b,rank-b])
            rec["tasks"][task] = dict(zip(names,matrix.mean(0)))
            points.append(matrix.mean(0))
            boots.append(bootstrap(task,ids,matrix,rng)[1])
    rec["mean"] = dict(zip(names,np.vstack([np.mean(points,axis=0),np.percentile(np.mean(boots,axis=0),
                                                        [2.5,97.5],axis=0)]).T.tolist()))
    print(rec["mean"],flush=True)
    with open("m24/u22_summary.json","x") as f:
        json.dump(rec,f,indent=2)


if __name__=="__main__":
    evaluate("u22",load,[(tag+"_"+method,b) for tag in TAGS for method in LOSSES for b in ("v1","wp64_rules")])
    aggregate()
