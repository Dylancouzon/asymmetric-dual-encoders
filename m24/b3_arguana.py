"""B3 amendment. Keep all ArguAna queries and count unreachable single positives as zero."""
import os
import numpy as np
import b3_run as r

NAME = "arguana"


def sources():
    src = r.sources("known")
    src["files"]["b3_arguana.py"] = r.sha(__file__)
    return src


def load(name, original=r.known):
    r.check(name==NAME,"amendment scope")
    ids,d,qids,texts,gold,provenance,files = original(name)
    docs = set(ids)
    r.check(len(docs)==8674 and len(qids)==len(gold)==1406 and
            all(len(g)==1 and next(iter(g.values()))>0 for g in gold.values()),"single positive")
    absent = {k for k,v in gold.items() if not docs.intersection(v)}
    r.check(len(absent)==5,"unreachable count")
    provenance.update(original_questions=r.digest([qids,texts,gold]),unreachable=len(absent))
    # A missing sole positive makes every possible ranking worth zero.
    return ids,d,qids,texts,{k:{} if k in absent else g for k,g in gold.items()},provenance,files


if __name__=="__main__":
    os.umask(0o077)
    r.known = load
    r.run("known",NAME,r.models(),sources())
    folder = r.OUT/"known"
    rec = r.read(folder/"arguana.json")
    r.check(rec["no_positive"]==5,"unreachable diagnostics")
    with np.load(folder/"arguana.npz",allow_pickle=False) as f:
        r.check(f["score"].shape==(3,1406) and np.all((f["score"]==0).sum(1)>=5),"all queries")
