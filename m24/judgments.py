"""Build an offline development cache from M7-pinned ESCI training judgments only."""
from collections import Counter, defaultdict
import hashlib
import json
import re
import time

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from prepare import ESCI, REV, ROOT, dataset, sha
from forums import FORUMS, forum
from universal import BASE, TOK

CACHE = ROOT/"judged"
LIMIT = 8192


def key(s):
    return hashlib.sha256(str(s).encode()).digest()


def norm(text):
    return tuple(re.findall(r"[^\W_]+",text.lower()))


def grams(words):
    n = 4 if len(words)<8 else 8
    return {words[i:i+n] for i in range(len(words)-n+1)}


def exclusions(tok):
    docs,questions,bags,ngrams = set(),set(),set(),set()
    for name in ("squad","esci",*FORUMS):
        d,q,_,_,_ = (forum if name in FORUMS else dataset)(name)
        docs.update(norm(s) for s in d)
        for s,enc in zip(q,tok.encode_batch_fast(q),strict=True):
            questions.add(norm(s))
            bags.add(tuple(sorted(enc.ids)))
            ngrams.update(grams(norm(s)))
    # Exclude every US test product ID, including alternate titles.
    test_products = set()
    for path in sorted(ESCI.glob("test-*.parquet")):
        t = pq.read_table(path,columns=["product_id"],filters=[("product_locale","=","us")])
        test_products.update(t["product_id"].to_pylist())
    return docs,questions,bags,ngrams,test_products


def select():
    paths = sorted(ESCI.glob("train-*.parquet"))
    if len(paths)!=11 or sha(BASE/"tokenizer.json")!=TOK:
        raise ValueError("source count or tokenizer")
    rev = json.loads(open("results/m7_trainmix_revisions.json").read())["datasets"]["tasksource/esci"]
    if rev!=ESCI.parent.name:
        raise ValueError("unregistered revision")
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    docs,questions,bags,ngrams,excluded = exclusions(tok)
    labels = defaultdict(dict)
    texts,queries,files = {},{},{}
    stats = Counter()
    for p in paths:
        files[p.name] = sha(p)
        if files[p.name]!=p.resolve().name:
            raise ValueError("training shard changed")
        table = pq.read_table(p,columns=["query_id","query","product_id","product_title","esci_label"],
            filters=[("product_locale","=","us"),("esci_label","in",["Exact","Irrelevant"])])
        for r in table.to_pylist():
            q,pid = str(r["query_id"]),r["product_id"]
            if pid in excluded:
                stats["rows_excluded_test_product"]+=1
                continue
            title = (r["product_title"] or "").strip()
            if not title or not (r["query"] or "").strip():
                continue
            if queries.setdefault(q,r["query"].strip())!=r["query"].strip():
                raise ValueError("query conflict")
            if labels[q].setdefault(pid,r["esci_label"])!=r["esci_label"]:
                raise ValueError("label conflict")
            texts[pid] = min(texts.get(pid,title),title)
    chosen = []
    for q in sorted(labels,key=key):
        if int.from_bytes(key("esci-us:"+q),"big")%50==0:
            stats["m7_heldout"]+=1
            continue
        words = norm(queries[q])
        bag = tuple(sorted(tok.encode(queries[q]).ids))
        if not words or words in questions or grams(words)&ngrams or bag in bags:
            stats["excluded_query"]+=1
            continue
        by_class = defaultdict(list)
        used = set()
        for pid in sorted(labels[q],key=key):
            name = norm(texts[pid])
            if not name or name in docs or name in used:
                continue
            used.add(name)
            by_class[labels[q][pid]].append(pid)
        pos,neg = by_class["Exact"][:2],by_class["Irrelevant"][:2]
        if not pos or not neg:
            stats["incomplete_pair"]+=1
            continue
        bags.add(bag)
        chosen.append((q,queries[q],pos,neg))
        if len(chosen)==LIMIT:
            break
    if not chosen:
        raise ValueError("empty training sample")
    ids = sorted({i for _,_,pos,neg in chosen for i in pos+neg})
    index = {p:i for i,p in enumerate(ids)}
    pairs = np.array([(j,index[a],index[b]) for j,(_,_,pos,neg) in enumerate(chosen)
                      for a in pos for b in neg],dtype=np.int32)
    source = dict(revision=rev,files=files,n_queries=len(chosen),n_documents=len(ids),
                  n_pairs=len(pairs),counts_before_limit=dict(stats),script=sha(__file__),
                  prepare=sha("m24/prepare.py"),forums=sha("m24/forums.py"),
                  train_ids_sha256=key(json.dumps(chosen)).hex(),tokenizer=TOK)
    return [x[1] for x in chosen],[texts[i] for i in ids],pairs,source


def run():
    CACHE.mkdir(parents=True,exist_ok=False)
    q,d,pairs,rec = select()
    print("sample",len(q),len(d),len(pairs),flush=True)
    import teacher as t
    import torch
    if t.TEACHER_REV!=REV or t.DOC_PREFIX or t.SPEC.post_dense!="2_Dense_1024":
        raise ValueError("teacher mismatch")
    rec.update(teacher=REV,teacher_code=sha("m7src/teacher.py"),prefix=t.QUERY_PREFIX,
               torch=torch.__version__,precision="Mac MPS fp16, float32 output")
    for name,rows,prefix in [("queries",q,t.QUERY_PREFIX),("titles",d,"")]:
        start = time.monotonic()
        blocks = []
        for i in range(0,len(rows),1024):
            b = t.encode(rows[i:i+1024],prefix=prefix,batch_tokens=4096,dtype=torch.float16)
            if b.shape!=(len(rows[i:i+1024]),1024) or not np.allclose(np.linalg.norm(b,axis=1),1.,atol=1e-5):
                raise ValueError("bad vectors")
            blocks.append(b)
            print(name,i+len(b),round(time.monotonic()-start,1),flush=True)
        np.save(CACHE/(name+".npy"),np.vstack(blocks))
        rec[name] = dict(order=t.sha_texts(rows),sha=sha(CACHE/(name+".npy")))
    np.save(CACHE/"pairs.npy",pairs)
    (CACHE/"questions.json").write_text(json.dumps(q))
    rec.update(pairs=sha(CACHE/"pairs.npy"),questions=sha(CACHE/"questions.json"))
    (CACHE/"meta.json").write_text(json.dumps(rec,indent=2))
    print("complete",flush=True)


if __name__=="__main__":
    run()
