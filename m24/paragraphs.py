"""Prepare U5's training-only paragraph bank and positive indexes."""
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from judgments import exclusions, grams, key, norm
from prepare import ROOT, REV, SQUAD, sha
from universal import BASE, TOK

BANK = ROOT/"paragraphs"


def select():
    path = SQUAD/"train-00000-of-00001.parquet"
    rev = json.loads(Path("results/m7_trainmix_revisions.json").read_text())["datasets"]["rajpurkar/squad"]
    if SQUAD.parent.name!=rev or sha(path)!=path.resolve().name or sha(BASE/"tokenizer.json")!=TOK:
        raise ValueError("source mismatch")
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    docs,questions,bags,ngrams,_ = exclusions(tok)
    bydoc = defaultdict(list)
    for r in pq.read_table(path,columns=["id","context","question"]).to_pylist():
        if int.from_bytes(key("squad-train:"+r["id"]),"big")%50:
            bydoc[r["context"]].append((r["id"],r["question"]))
    selected,rows = [],[]
    for doc in sorted(bydoc,key=key):
        if norm(doc) in docs:
            continue
        eligible = []
        for qid,s in sorted(bydoc[doc]):
            words = norm(s)
            bag = tuple(sorted(tok.encode(s).ids))
            if not words or words in questions or grams(words)&ngrams or bag in bags:
                continue
            bags.add(bag)
            eligible.append((qid,s,len(selected)))
        if eligible:
            rows.extend(eligible)
            selected.append(doc)
        if len(selected)==2048:
            break
    rows = sorted(rows,key=lambda r:key(r[0]))[:8192]
    if len(selected)!=2048 or len(rows)<2:
        raise ValueError("insufficient sample")
    rec = dict(revision=rev,source=sha(path),n_docs=len(selected),n_queries=len(rows),
               ids=key(json.dumps(rows)).hex(),script=sha(__file__),filters=sha("m24/judgments.py"),
               prepare=sha("m24/prepare.py"),forums=sha("m24/forums.py"),tokenizer=TOK)
    return [r[1] for r in rows],selected,[r[2] for r in rows],rec


def run():
    BANK.mkdir(exist_ok=False)
    queries,docs,pos,rec = select()
    print("sample",len(queries),len(docs),flush=True)
    import teacher as t
    import torch
    if t.TEACHER_REV!=REV or t.DOC_PREFIX or t.SPEC.post_dense!="2_Dense_1024":
        raise ValueError("teacher")
    rec.update(teacher=REV,prefix=t.QUERY_PREFIX,teacher_code=sha("m7src/teacher.py"),
               torch=torch.__version__,precision="MPS fp16, float32 output")
    for key_name,rows,prefix in [("queries",queries,t.QUERY_PREFIX),("docs",docs,"")]:
        blocks = []
        start = time.monotonic()
        for i in range(0,len(rows),512):
            b = t.encode(rows[i:i+512],prefix=prefix,batch_tokens=4096,dtype=torch.float16)
            if b.shape!=(len(rows[i:i+512]),1024) or not np.allclose(np.linalg.norm(b,axis=1),1.,atol=1e-5):
                raise ValueError("bad vectors")
            blocks.append(b)
            print(key_name,i+len(b),round(time.monotonic()-start,2),flush=True)
        path = BANK/(key_name+".npy")
        np.save(path,np.vstack(blocks))
        rec[key_name] = dict(sha=sha(path),order=t.sha_texts(rows))
    (BANK/"pairs.json").write_text(json.dumps([queries,pos]))
    rec["pairs"] = sha(BANK/"pairs.json")
    (BANK/"meta.json").write_text(json.dumps(rec,indent=2))
    print("complete",flush=True)


if __name__=="__main__":
    run()
