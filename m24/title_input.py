"""U37. Use aggregate unigram counts from English Wikipedia's main title dump."""
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import time
import numpy as np
from tokenizers import Tokenizer
from blocks import tokenize
from prepare import ROOT,REV,sha
from unseen import UNION
from word_repeat import digest

OUT = ROOT/"titles"
NAME = "enwiki-20261201-all-titles-in-ns0.gz"
URL = "https://dumps.wikimedia.org/enwiki/20261201/"+NAME
SOURCE = "c35cbf711e062693ca31aa3a7802b0dac4a8b68d9865ca78cb069307ae141faf"
N = 131072


def main():
    path = OUT/NAME
    if (sha(path)!=SOURCE or digest(UNION)!=json.loads(Path("m24/u16.json").read_text())["bundles"]["union"]["files"]):
        raise ValueError("input")
    start = time.monotonic()
    tok = tokenize()
    prior = set(Tokenizer.from_file(str(UNION/"tokenizer.json")).get_vocab())
    counts = Counter()
    pieces = re.compile(r"[^\W_]+")
    with gzip.open(path,"rt",encoding="utf8") as f:
        if next(f)!="page_title\n":
            raise ValueError("title header")
        for n,line in enumerate(f,1):
            for s in pieces.findall(line):
                if 4<=len(s)<=32 and s.isascii() and s.isalpha():
                    k = s.lower()
                    if k not in prior:
                        counts[k] += 1
            if n in (100000,500000) or n%5000000==0:
                print(n,len(counts),time.monotonic()-start,flush=True)
    candidates = sorted(counts,key=lambda w:(-counts[w],w))
    keys,rows = [],[]
    for i in range(0,len(candidates),8192):
        batch = candidates[i:i+8192]
        for word,e in zip(batch,tok.encode_batch_fast(batch),strict=True):
            ids = e.ids[1:-1]
            if len(ids)<2 or 100 in ids or tok.decode(ids)!=word:
                continue
            keys.append((word,counts[word]))
            rows.append(ids)
            if len(rows)==N:
                break
        if len(rows)==N:
            break
    if len(rows)!=N or len(set(map(tuple,rows)))!=N:
        raise ValueError("vocabulary")
    with (OUT/"terms.json").open("x") as f:
        json.dump(keys,f)
    with (OUT/"title_ids.npz").open("xb") as f:
        np.savez_compressed(f,ptr=np.cumsum([0]+list(map(len,rows)),dtype="i4"),
                            ids=np.concatenate(rows).astype("i4"))
    rec = dict(url=URL,sha=SOURCE,credit="English Wikipedia contributors, CC BY-SA 4.0. Derived word counts.",
               license="https://creativecommons.org/licenses/by-sa/4.0/",titles=n,candidates=len(counts),
               terms=sha(OUT/"terms.json"),data=sha(OUT/"title_ids.npz"),n=N,minimum=keys[-1][1],
               script=sha(__file__),teacher=sha("m7src/teacher.py"),helper=sha("m24/dict_worker.py"),
               rev=REV,u16=sha("m24/u16.json"))
    with (OUT/"titles.json").open("x") as f:
        json.dump(rec,f,indent=2)
    print(n,len(counts),len(rows),keys[-1][1],time.monotonic()-start,flush=True)


if __name__=="__main__":
    main()
