"""Verify U5 sample provenance, article sharing and paired positive identity."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from replicate import ORIGINAL,draw,BANK
from prepare import ROOT,SQUAD,sha
from universal import BASE


def digest(texts):
    h = hashlib.sha256()
    for text in texts:
        h.update(text.encode("utf-8","surrogatepass")+b"\0")
    return h.hexdigest()


def audit(dest):
    train = pq.read_table(SQUAD/"train-00000-of-00001.parquet",columns=["title","context","question"])
    pairs,titles = set(),{}
    for r in train.to_pylist():
        pairs.add((r["question"],r["context"]))
        titles.setdefault(r["context"],set()).add(r["title"])
    tokenizer = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=512)
    samples = {}
    report = dict(script=sha(__file__),samples={},overlap={})
    for i,name in enumerate(("u5","u5b","u5c")):
        path = BANK if i==0 else ROOT/("paragraphs_"+name[-1])
        q,d,labels,m = ORIGINAL() if i==0 else draw(i-1)
        rec = json.loads((path/"meta.json").read_text())
        if (rec["queries"]["order"]!=digest(q) or rec["docs"]["order"]!=digest(d)
            or json.loads((path/"pairs.json").read_text())!=[q,labels]
            or not all(rec[k]==v for k,v in m.items())
            or not all((s,d[k]) in pairs for s,k in zip(q,labels,strict=True))):
            raise ValueError("training alignment")
        sets = dict(articles=set.union(*(titles[t] for t in d)),paragraphs=set(d),
                    bags={tuple(sorted(e.ids)) for e in tokenizer.encode_batch_fast(q)})
        samples[name] = sets
        report["samples"][name] = {k:len(v) for k,v in sets.items()}
    for a,b in combinations(samples,2):
        overlap = {k:len(v&samples[b][k]) for k,v in samples[a].items()}
        if overlap["paragraphs"] or overlap["bags"] or (a=="u5b" and overlap["articles"]):
            raise ValueError(overlap)
        report["overlap"][a+"_"+b] = overlap
    print(report)
    with Path(dest).open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    audit(sys.argv[1])
