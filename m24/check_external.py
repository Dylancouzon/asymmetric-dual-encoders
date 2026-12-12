"""Sensitivity to precision and the serving path, using direct positive ranks."""
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np

from external_data import SETS, source
from universal import BASE, ROOT, sha
sys.path.insert(0,"m11/release")
from zero_encoder import ZeroQueryEncoder


def ranks(v,d,g):
    x = np.asarray(d,dtype="d")
    ranks = []
    for lo in range(0,len(v),256):
        scores = v[lo:lo+256].astype("d") @ x.T
        idx = np.asarray(g[lo:lo+256])
        target = scores[np.arange(len(idx)),idx,None]
        ranks.extend(1+(scores>target).sum(1)+((scores==target)&(np.arange(len(x))<idx[:,None])).sum(1))
    return np.asarray(ranks)


def run(out):
    ref = json.loads(Path("m24/external.json").read_text())
    results = {}
    if sha(BASE/"model.npz")!="a7007b1a6af120b976f093fd69ddcb5001996ec0b84b5864b4fd25d7af878abf":
        raise ValueError("unexpected reference")
    zero = ZeroQueryEncoder(BASE)
    for task in SETS:
        q,d,ids,gold,sources = source(task)
        root = ROOT/task
        meta = ref["tasks"][task]["inputs"]
        if sources!=meta["files"] or any(sha(root/(k+".npy"))!=meta[k]["digest"] for k in ("docs","queries")):
            raise ValueError("changed inputs")
        if not all(len(g)==1 for g in gold):
            raise ValueError("not a single positive")
        docs,t = np.load(root/"docs.npy"),np.load(root/"queries.npy")
        z = zero.encode(q)
        g = [gs[0] for gs in gold]
        freqs = Counter(d)
        unique = sorted({s:i for i,s in reversed(list(enumerate(d)))}.values())
        to = {d[idx]:j for j,idx in enumerate(unique)}
        results[task] = {"repeated_positive":sum(freqs[d[i]]>1 for i in g)}
        with np.load("m24/external.npz") as paired:
            if paired[task+"_ids"].tolist()!=ids:
                raise ValueError("query alignment")
            for label,matrix,truth in [("full",docs,g),("unique",docs[unique],[to[d[i]] for i in g])]:
                for name,qv in [("v1",z),("stella",t)]:
                    r = ranks(qv,matrix,truth)
                    s = np.where(r<=10,1/np.log2(1+r),0.)
                    key = label+"_"+name
                    hits = np.unpackbits(paired[task+"_"+key],axis=1)[:,:10]
                    old = np.where(hits.any(1),hits.argmax(1)+1,11)
                    results[task][key] = dict(ndcg10=float(s.mean()),changed=int((old!=np.minimum(r,11)).sum()),
                        difference=float(s.mean()-ref["tasks"][task][label][name]))
        print(task,results[task],flush=True)
    with Path(out).open("x") as f:
        json.dump(dict(script=sha(__file__),loader=sha("m11/release/zero_encoder.py"),
                       source=sha("m24/external.json"),tasks=results),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    run(sys.argv[1])
