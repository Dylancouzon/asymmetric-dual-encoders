"""G11 failure check. Aggregate counts, no publication of queries."""
from pathlib import Path
import re
import numpy as np
import shop_edits as s
import repair_input as repair
from public_words import read,save,sha

if __name__=="__main__":
    r = read(s.FILE)
    meta,docs,q,v,gold,model = s.cohort()
    if meta!=r["data"] or r["changes"]!=s.summary(r):
        raise ValueError("cohort")
    fix = repair.correct(repair.dictionary(model))
    w = 1/np.log2(np.arange(2,12))
    def dcg(k):
        flags = np.unpackbits(np.frombuffer(bytes.fromhex(r["packed"][k]),dtype="u1")).reshape(len(q),16)
        return flags[:,:10]@w
    delta = dcg("fix")-dcg("full")
    masks = {"split":[],"uppercase":[],"original_in_exact":[]}
    for text,y,ids in zip(q,v,gold,strict=True):
        masks["split"].append(len(y.split())>len(text.split()))
        masks["uppercase"].append(text.lower()!=text)
        tokens = {x[0] for x in repair.PATTERN.finditer(text) if fix(x[0])!=x[0]}
        if not tokens:
            raise ValueError("missing edit")
        masks["original_in_exact"].append(any(tokens.intersection(re.findall(r"\w+",docs[i].lower())) for i in ids))
    result = dict(source=sha(__file__),parent=sha(s.FILE),groups={})
    for k,m in masks.items():
        a = delta[m]
        result["groups"][k] = dict(n=len(a),wins=int((a>0).sum()),losses=int((a<0).sum()))
    print(result)
    save(Path("m24/shop_audit.json"),result)
