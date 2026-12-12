"""U5 repeats. Separate the two training pools at article level."""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

import paragraphs as p
from judgments import exclusions, grams, key, norm
from universal import BASE, ROOT, compile_models, sha

ORIGINAL = p.select
BANK = p.BANK


def draw(half):
    q0,d0,_,meta = ORIGINAL()
    if meta["ids"]!=json.loads((BANK/"meta.json").read_text())["ids"]:
        raise ValueError("initial selection changed")
    path = p.SQUAD/"train-00000-of-00001.parquet"
    rows = pq.read_table(path,columns=["id","title","context","question"]).to_pylist()
    split = sorted({r["title"] for r in rows},key=key)
    eligible = set(split[half::2])
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    docs,questions,bags,ngrams,_ = exclusions(tok)
    docs.update(norm(text) for text in d0)
    bags.update(tuple(sorted(e.ids)) for e in tok.encode_batch_fast(q0))
    if half:
        prior = json.loads((ROOT/"paragraphs_b/pairs.json").read_text())[0]
        bags.update(tuple(sorted(e.ids)) for e in tok.encode_batch_fast(prior))
    bydoc = {}
    titles = {}
    for r in rows:
        if r["title"] not in eligible or int.from_bytes(key("squad-train:"+r["id"]),"big")%50==0:
            continue
        bydoc.setdefault(r["context"],[]).append((r["id"],r["question"]))
        titles[r["context"]] = r["title"]
    texts,kept = [],[]
    for doc in sorted(bydoc,key=key):
        if norm(doc) in docs:
            continue
        candidates = []
        for qid,s in sorted(bydoc[doc]):
            words = norm(s)
            bag = tuple(sorted(tok.encode(s).ids))
            if not words or words in questions or grams(words)&ngrams or bag in bags:
                continue
            bags.add(bag)
            candidates.append((qid,s,len(texts)))
        if candidates:
            kept.extend(candidates)
            texts.append(doc)
        if len(texts)==2048:
            break
    kept = sorted(kept,key=lambda r:key(r[0]))[:8192]
    if len(texts)!=2048 or len(kept)!=8192:
        raise ValueError((len(texts),len(kept)))
    meta.update(half=half,repeat_script=sha(__file__),n_articles=len({titles[t] for t in texts}),
                ids=key(json.dumps(kept)).hex(),n_queries=len(kept),n_docs=len(texts))
    return [r[1] for r in kept],texts,[r[2] for r in kept],meta


def prepare():
    for i,letter in enumerate("bc"):
        p.BANK = ROOT/("paragraphs_"+letter)
        p.select = lambda:draw(i)
        p.run()


def train(letter):
    import listwise
    if letter not in ("b","c"):
        raise ValueError(letter)
    listwise.BANK = ROOT/("paragraphs_"+letter)
    def arms(w,record):
        for name,a in listwise.variants(w,record):
            if name=="labels":
                yield name,a
            elif name=="every":
                yield name,a
                return
    compile_models("u5"+letter,arms)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    else:
        train(sys.argv[1])
