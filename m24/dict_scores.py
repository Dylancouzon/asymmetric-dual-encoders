"""U26. Evaluate a frozen dictionary of independently selected adjacent words."""
import json
import numpy as np
from dict_inputs import OUT,ROLES,split
from dict_worker import load_keys
from directions import norm
from omit_input import PARENT
from probe_scores import evaluate
from rule_scores import models
from rules import flatten,predict
from screen import TASKS,TextEmbedding
from universal import sha
from word_repeat import digest

SMALL = 131072


def validated(rec):
    job = json.loads((OUT/"edge_job.json").read_text())
    r = json.loads((OUT/"edge_receipt.json").read_text())
    ref = json.loads((OUT/"reference.json").read_text())
    if (job["script"]!=sha("m24/dict_inputs.py") or job["parent"]!=sha(ROLES/"source.json")
        or job["worker"]!=sha("m24/dict_worker.py") or job["teacher"]!=sha("m7src/teacher.py")
        or r["job"]!=sha(OUT/"edge_job.json") or r["out"]!=sha(OUT/"edge_out.npz")
        or r["agreement"]<.999 or not r["resume"] or len(r["parts"])!=1+(job["n"]+16383)//16384
        or ref["script"]!=sha("m24/dict_reference.py") or ref["output"]!=sha(OUT/"reference.npz")
        or ref["job"]!=r["job"] or ref["prompt"]!=r["prefix"]):
        raise ValueError("inputs")
    words,pairs = load_keys(OUT/"edge_keys.npz",job)
    with np.load(OUT/"edge_out.npz") as f:
        q,s = f["codes"],f["scale"]
    if (q.shape!=(len(pairs),1024) or q.dtype!=np.int8 or s.shape!=(len(q),)
        or s.dtype!=np.float32 or not (np.isfinite(s)&(s>0)).all()):
        raise ValueError("encoded values")
    with np.load(OUT/"reference.npz") as f:
        sel,delta = f["idx"],f["delta"]
    np.testing.assert_array_equal(sel,np.linspace(0,len(pairs)-1,512,dtype=int))
    new = q[sel]*s[sel,None]
    agree = (norm(new)*norm(delta)).sum(1)
    error = np.linalg.norm(new-delta,axis=1)/np.linalg.norm(delta,axis=1)
    if not (agree.min()>.998 and error.max()<.04):
        raise ValueError(("replay",agree.min(),error.max()))
    rec.update(dict_job=job,dict_worker=r,reference=ref,min_cosine=float(agree.min()),max_relative=float(error.max()))
    return words,pairs,q,s


def parent():
    from pathlib import Path
    if digest(PARENT)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]:
        raise ValueError("parent")
    enc = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(PARENT.resolve()),local_files_only=True)
    _,trees,_,tok = models()
    cont = [tok.id_to_token(i).startswith("##") for i in range(30522)]
    def inputs(texts):
        bags = [e.ids for e in tok.encode_batch_fast(texts)]
        q = np.stack(list(enc.query_embed(texts,batch_size=64)))
        c = predict(trees["correction"],*flatten(bags))
        return q+c,[split(row,cont) for row in bags]
    return inputs


def load(rec):
    words,pairs,q,s = validated(rec)
    index = {w:i for i,w in enumerate(words)}
    keys = {int(k):i for i,k in enumerate(pairs[:,0].astype("i8")*len(words)+pairs[:,1])}
    if len(keys)!=len(pairs) or len(index)!=len(words):
        raise ValueError("duplicates")
    inputs = parent()
    rec.update(script=sha(__file__),usage={},storage={})
    for name,n in [("small",SMALL),("all_pairs",len(q))]:
        # Flat arrays. Lookup structure and container overhead excluded.
        rec["storage"][name] = dict(n=n,values=q[:n].nbytes+s[:n].nbytes,keys=pairs[:n].nbytes,
                                    vocabulary=4*(sum(map(len,words))+len(words)+1))
    def encode(task,texts,z):
        raw,rows = inputs(texts)
        small,full = np.zeros_like(raw),np.zeros_like(raw)
        count = [0,0,0]
        for i,row in enumerate(rows):
            n = len(row)-1
            if n<=0:
                continue
            indices = [index.get(w) for w in row]
            hits = [keys.get(u*len(words)+v) for u,v in zip(indices,indices[1:]) if u is not None and v is not None]
            ids = np.array([k for k in hits if k is not None],dtype=int)
            count[0]+=n
            count[1]+=int((ids<SMALL).sum())
            count[2]+=len(ids)
            if len(ids):
                v = q[ids]*s[ids,None]
                full[i] = v.sum(0)/(2*np.sqrt(n))
                small[i] = v[ids<SMALL].sum(0)/(2*np.sqrt(n))
        rec["usage"][task] = dict(edges=count[0],small=count[1],all_pairs=count[2])
        return dict(wp64_rules=norm(raw),small=norm(raw+small),all_pairs=norm(raw+full))
    return encode


if __name__=="__main__":
    evaluate("u26",load,[(a,b) for a in ("small","all_pairs") for b in ("wp64_rules","v1")]+
             [("all_pairs","small")])
    with np.load("m24/u26.npz") as new,np.load("m24/compact_rule.npz") as ref:
        for task in TASKS:
            np.testing.assert_array_equal(new[task+"_wp64_rules"],ref[task+"_wp64_rules"])
