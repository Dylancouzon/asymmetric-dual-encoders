"""B3 supplementary checks on ambiguous grades and negation pairs."""
import hashlib
import math
import os
import sys
import numpy as np
import b3_embed as b
import b3_run as r
from b3_report import PAIRS,KEYS,stats


def panel(name):
    folder = r.OUT/"external"
    p = folder/(name+".npz")
    rec = r.read(folder/(name+".json"))
    identity = rec["identity"]
    r.check(rec["inputs"]==r.sources("external") and r.sha(p)==rec["paired"],"run changed")
    ids,d,qids,texts,gold,prov,files = b.inputs(name)
    r.check(identity["index"]==prov and identity["files"]==files and
            identity["questions"]==r.digest([qids,texts,gold]),"input mismatch")
    return ids,d,qids,texts,gold,identity,p


def wands():
    ids,d,qids,texts,gold,_,p = panel("wands")
    r.record_access("wands")
    docs,_,q,qs,upper = b.wands.load(b.PRIVATE/"wands",upper=True)
    r.check(ids==docs and q==qids and qs==texts,"alignment")
    keep = np.array([gold[k]==upper[k] for k in q])
    r.check(keep.sum()==466,"conflicts")
    with np.load(p,allow_pickle=False) as f:
        y = f["score"]
        z = r.ex.ndcg(f["idx"],q,ids,upper)
        np.testing.assert_allclose(z,r.audit._scores(q,ids,upper,f["idx"],f["similarity"]),atol=1e-12,rtol=0)
        np.testing.assert_array_equal(y[:,keep],z[:,keep])
    intervals = {}
    for key,(a,c) in zip(KEYS,PAIRS,strict=True):
        choices = np.stack([y[a]-y[c],z[a]-z[c]])
        pts = choices[:,~keep]
        masks = (np.arange(2**14)[:,None] >> np.arange(14))&1
        means = (pts[masks,np.arange(14)].sum(1)+choices[0,keep].sum())/len(q)
        bounds = [choices.min(0).mean(),choices.max(0).mean()]
        np.testing.assert_allclose(bounds,[means.min(),means.max()],atol=1e-14,rtol=0)
        intervals[key] = bounds
    return dict(paired=r.sha(p),unambiguous=stats(y[:,keep].mean(1),None),upper=stats(z.mean(1),None),
                reference=stats(y.mean(1),None),bounds=intervals)


def nevir():
    ids,d,qids,texts,gold,identity,p = panel("nevir")
    q,_ = r.encode(texts,r.models())
    r.check([hashlib.sha256(x).hexdigest() for x in q]==identity["q"] and len(ids)==len(qids)==2766,"query lock")
    for j,k in enumerate(qids):
        r.check(k.rsplit(":",1)[0]==qids[j^1].rsplit(":",1)[0] and gold[k]=={ids[j]:1},"pair")
    out = {}
    for key,z in zip(r.ARMS,q.astype(np.float64),strict=True):
        score = np.array([[math.fsum(v*d[j]),math.fsum(v*d[j^1])] for j,v in enumerate(z)])
        wins = score[:,0]>score[:,1]
        ties = score[:,0]==score[:,1]
        both = wins.reshape(-1,2).all(1)
        out[key] = dict(both=int(both.sum()),pairs=len(both),accuracy=float(both.mean()),
                        one=int((wins.reshape(-1,2).sum(1)==1).sum()),tied_comparisons=int(ties.sum()),
                        distinct_queries=int((z[::2]!=z[1::2]).any(1).sum()))
    return dict(paired=r.sha(p),models=out)


if __name__=="__main__":
    os.umask(0o077)
    out = r.ROOT/"b3_sensitivity.json"
    rec = dict(script=r.sha(__file__),report=r.sha(r.ROOT/"b3_report.py"),wands=wands(),nevir=nevir())
    if len(sys.argv)==1:
        r.save(out,rec)
    r.check(r.read(out)==rec,"supplementary results")
    print(rec["wands"]["bounds"],rec["nevir"]["models"])
