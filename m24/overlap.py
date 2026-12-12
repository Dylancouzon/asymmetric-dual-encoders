"""Stricter query overlap check across lengths. Uses only M24 development texts."""
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from prepare import ROOT, dataset, sha
from forums import FORUMS,forum
from judgments import norm
from universal import BASE,compile_models

BANKS = dict(u4="judged",u5="paragraphs",u5b="paragraphs_b",u5c="paragraphs_c")


def windows(w,k):
    return {w[i:i+k] for i in range(len(w)-k+1)}


def index():
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    questions,short,long,eights,bags = set(),set(),set(),set(),set()
    for task in ("squad","esci",*FORUMS):
        q = (forum if task in FORUMS else dataset)(task)[1]
        for text,e in zip(q,tok.encode_batch_fast(q),strict=True):
            w = norm(text)
            questions.add(w)
            (short if len(w)<8 else long).update(windows(w,4))
            eights.update(windows(w,8))
            bags.add(tuple(sorted(e.ids)))
    return tok,questions,short,long,eights,bags


def flags(tag,dev):
    tok,questions,short,long,eights,bags = dev
    bank = ROOT/BANKS[tag]
    if tag=="u4":
        q = json.loads((bank/"questions.json").read_text())
    else:
        q = json.loads((bank/"pairs.json").read_text())[0]
    rows = []
    for text,e in zip(q,tok.encode_batch_fast(q),strict=True):
        w = norm(text)
        f = windows(w,4)
        rows.append([w in questions,tuple(sorted(e.ids)) in bags,bool(windows(w,8)&eights),
                     bool(f & (long if len(w)<8 else short)),bool(f&short or f&long)])
    hits = np.array(rows,dtype=bool)
    counts = dict(zip(["exact","bags","eight","cross_length_four","any_four"],
                      hits.sum(0).tolist(),strict=True))
    keep = ~hits.any(axis=1)
    counts.update(kept=int(keep.sum()),total=len(q),input=sha(bank/"meta.json"))
    return keep,counts


def train(tag):
    import listwise as l
    l.BANK = ROOT/BANKS[tag]
    original = l.load
    keep,counts = flags(tag,index())
    ref = json.loads(Path("m24/overlap.json").read_text())
    if counts!=ref["sets"][tag] or sha(__file__)!=ref["script"]:
        raise ValueError("overlap inputs changed")
    def strict_load():
        rec,x,y,d,t = original()
        rec.update(kept_queries=int(keep.sum()),overlap=sha("m24/overlap.json"),strict=sha(__file__))
        return rec,x[keep],y[keep],d,t[keep]
    l.load = strict_load
    def arms(w,record):
        for name,a in l.variants(w,record):
            yield name,a
            if name=="every":
                return
    compile_models(tag+"_strict",arms)


if __name__=="__main__":
    if sys.argv[1]=="audit":
        dev = index()
        result = dict(script=sha(__file__),sets={k:flags(k,dev)[1] for k in BANKS})
        print(result)
        with Path("m24/overlap.json").open("x") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    else:
        train(sys.argv[1])
