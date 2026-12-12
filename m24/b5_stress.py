"""B5. Exact diagnostic comparisons. Never access historical tests."""
import hashlib
import os
import sys
import time
import numpy as np
import b3_run as r
import b3_embed as b
import b3_sensitivity as s
from query_noise import KINDS,edits
from generalize import variant

DEST = r.OUT/"stress"
OUTPUT = r.ROOT/"b5_stress.json"


def sources():
    return {k:r.sha(r.ROOT/k) for k in ("b5_stress.py","query_noise.py","b3_sensitivity.py",
                                        "b3_sensitivity.json","b3_external_scores.json")}


def evaluate(q,d,qids,ids,gold):
    idx,sim = r.ex.rank(q,d,qids,ids,doc_block=65536,query_block=192)
    y = r.ex.ndcg(idx,qids,ids,gold)
    check = r.audit.check(q,d,qids,ids,gold,idx,sim,y)
    return y,idx,check["ndcg_max_abs_error"]


def summarize(data,mask):
    def avg(tag):
        return data[tag][:,mask].mean(1)
    a,full,c = avg("base")
    pieces = avg("shared")[1]
    out = dict(n=int(mask.sum()),v1=a,full=full,compact=c,shared=pieces,
               shared_gain=pieces-a,extra_words=full-pieces,compact_gain=c-a,edits={})
    for kind in KINDS:
        v,u,w = avg(kind)
        out["edits"][kind] = dict(changed=int(data[kind+"_changed"][mask].sum()),v1=v,full=u,compact=w,
                                  gain=w-v,v1_loss=a-v,compact_loss=c-w,extra_loss=(c-w)-(a-v))
    return out


def inspect(name):
    path = DEST/(name+".npz")
    meta = r.read(DEST/(name+".json"))
    parent = r.read(r.ROOT/"b3_external_scores.json")["results"][name]
    r.check(meta["sources"]==sources() and meta["paired"]==r.sha(path)
            and meta["parent"]==parent["paired"] and max(meta["errors"].values())<=1e-12,"source")
    n = parent["queries"]
    with np.load(path,allow_pickle=False) as f:
        for k in ("base","shared",*KINDS):
            x = f[k]
            r.check(x.shape==(3,n) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1+1e-12,"scores")
        np.testing.assert_allclose(f["base"].mean(1),[parent["means"][k] for k in r.ARMS],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(f["shared"][[0,2]],f["base"][[0,2]])
        np.testing.assert_array_equal(f["shared"][1,~f["hit"]],f["base"][1,~f["hit"]])
        meta["all"] = summarize(f,np.ones(n,dtype=bool))
        if name=="wands":
            r.check(f["clear"].sum()==466,"WANDS ambiguous")
            meta["unambiguous"] = summarize(f,f["clear"])
    return meta


def run(name,objects,shared):
    path = DEST/(name+".npz")
    rec = DEST/(name+".json")
    if rec.exists():
        inspect(name)
        return
    r.guard()
    ids,d,qids,texts,gold,identity,p = s.panel(name)
    q,masks = r.encode(texts,objects)
    r.check([hashlib.sha256(x).hexdigest() for x in q]==identity["q"],"query vector mismatch")
    with np.load(p,allow_pickle=False) as f:
        data = dict(base=f["score"],hit=f["hit"])
        np.testing.assert_array_equal(data["hit"],masks["hit"])
        clean = f["idx"]
    if name=="wands":
        r.record_access(name)
        upper = b.wands.load(b.PRIVATE/"wands",upper=True)[-1]
        data["clear"] = np.array([gold[k]==upper[k] for k in qids])
    for i,text in enumerate(texts):
        x,seg,*_ = shared.encode(text,True)
        r.check(all(j<r.N for j in seg),"dedicated word")
        if not data["hit"][i]:
            np.testing.assert_array_equal(q[1,i],x)
            np.testing.assert_array_equal(q[2,i],x)
        q[1,i] = x
    r.ix.docs.validate(q[1],len(texts),np.float32,1e-5)
    errors = {}
    hashes = dict(shared=hashlib.sha256(q).hexdigest())
    data["shared"],idx,errors["shared"] = evaluate(q,d,qids,ids,gold)
    np.testing.assert_array_equal(idx[[0,2]],clean[[0,2]])
    for k,edited in zip(KINDS,zip(*(edits(t) for t in texts),strict=True),strict=True):
        r.guard()
        changed = np.array([x!=y for x,y in zip(texts,edited,strict=True)])
        qe,_ = r.encode(list(edited),objects)
        hashes[k] = hashlib.sha256(qe).hexdigest()
        data[k+"_changed"] = changed
        data[k],idx,errors[k] = evaluate(qe,d,qids,ids,gold)
        np.testing.assert_array_equal(idx[:,~changed],clean[:,~changed])
        print(name,k,"checked",flush=True)
    with path.open("xb") as f:
        np.savez_compressed(f,**data)
    r.save(rec,dict(sources=sources(),parent=r.sha(p),paired=r.sha(path),errors=errors,vectors=hashes))
    inspect(name)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        DEST.mkdir(exist_ok=True)
        objects = r.models()
        shared = variant(objects[1],disable_words=True)
        start = time.monotonic()
        for name in b.names():
            r.check(time.monotonic()-start<1800,"deadline")
            run(name,objects,shared)
    results = {k:inspect(k) for k in b.names()}
    if len(sys.argv)==1:
        r.save(OUTPUT,results)
    r.check(r.read(OUTPUT)==results,"receipt")
    print("verified B5")
