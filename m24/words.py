"""U14. Mine complete words only from screened training queries and encode offline."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from overlap import index,windows
from judgments import norm
from prepare import ROOT,sha,REV
from universal import BASE,TOK

OUT = ROOT/"words"
FIT = Path("work/m15_1/fit_texts.json")
DIGEST = "85b45c94908ae46106036d1b2bbd1b350c80ad172094c6051e6cc9c3dad29ba5"


def vocabulary():
    if sha(FIT)!=DIGEST or sha(BASE/"tokenizer.json")!=TOK:
        raise ValueError("source")
    tok,questions,short,long,_,bags = index()
    banned = short|long
    texts = json.loads(FIT.read_text())
    counts = Counter()
    kept = 0
    for i in range(0,len(texts),4096):
        batch = texts[i:i+4096]
        for s,e in zip(batch,tok.encode_batch_fast(batch),strict=True):
            w = norm(s)
            if w in questions or windows(w,4)&banned or tuple(sorted(e.ids)) in bags:
                continue
            counts.update(a for a in w if 4<=len(a)<=32 and a.isascii() and a.isalpha())
            kept+=1
    keys = []
    words = sorted(counts,key=lambda w:(-counts[w],w))
    for i in range(0,len(words),8192):
        batch = words[i:i+8192]
        for word,e in zip(batch,tok.encode_batch_fast(batch),strict=True):
            ids = e.ids[1:-1]
            if len(ids)>1 and 100 not in ids:
                keys.append((word,ids))
    print("eligible",len(keys),"queries",kept,flush=True)
    return keys[:65536],kept


def encode():
    OUT.mkdir(exist_ok=False)
    keys,kept = vocabulary()
    (OUT/"keys.json").write_text(json.dumps(keys))
    import teacher as t
    import torch
    if t.TEACHER_REV!=REV or t.DEVICE!="mps":
        raise ValueError("teacher")
    tt,model = t.load_teacher(dtype=torch.float16)
    dense = t.load_post_dense(t.SPEC)
    start = time.monotonic()
    blocks = []
    with torch.no_grad():
        for i in range(0,len(keys),256):
            sub = keys[i:i+256]
            b = tt([t.QUERY_PREFIX+w for w,_ in sub],padding=True,return_tensors="pt").to("mps")
            h = model(**b).last_hidden_state
            v = t.pool_project_normalize(h,b["attention_mask"],"mean",dense).cpu().numpy()
            if not np.allclose(np.linalg.norm(v,axis=1),1,atol=1.e-5):
                raise ValueError("vector norms")
            blocks.append(v)
            if i%5120==0:
                print(i,len(keys),time.monotonic()-start,flush=True)
    np.save(OUT/"teacher.npy",np.vstack(blocks))
    with (OUT/"meta.json").open("x") as f:
        json.dump(dict(source=DIGEST,kept=kept,n=len(keys),teacher=REV,prompt=t.QUERY_PREFIX,
                  script=sha(__file__),tokenizer=TOK,keys=sha(OUT/"keys.json"),words=sha(OUT/"teacher.npy"),
                  torch=torch.__version__,precision="MPS fp16",teacher_code=sha("m7src/teacher.py"),
                  exclusions=sha("m24/overlap.py")),f,indent=2)


if __name__=="__main__":
    encode()
