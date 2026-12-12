"""D4 diagnostic only. Encodings of development blocks cannot ship."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer
from prepare import ROOT,REV,HUB,sha,dataset
from forums import FORUMS,forum
from overlap import BANKS,flags,index

DIR = ROOT/"blocks"
BASE = HUB/"models--DylanCouzon--zero-query-encoder-v1/snapshots/d06c1cc2b0cbf77be922459bfffe063873e69a3b"
TASKS = ("squad","esci",*FORUMS)


def tokenize():
    if sha(BASE/"tokenizer.json")!="997eaeff157a7d4db899b8f2278ad3db6e323e609ae956b9c5035550f581eeee":
        raise ValueError("tokenizer")
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.enable_truncation(max_length=512)
    tok.no_padding()
    return tok


def training(tok):
    vocab = set()
    audit = json.loads(Path("m24/overlap.json").read_text())
    dev = index()
    n = 0
    for name,folder in BANKS.items():
        path = ROOT/folder
        keep,counts = flags(name,dev)
        if counts!=audit["sets"][name]:
            raise ValueError("input mismatch")
        if name=="u4":
            q = json.loads((path/"questions.json").read_text())
        else:
            q = json.loads((path/"pairs.json").read_text())[0]
        texts = [s for s,k in zip(q,keep,strict=True) if k]
        n += len(texts)
        for row in tok.encode_batch_fast(texts):
            ids = row.ids[1:-1]
            for i in range(len(ids)):
                for length in range(1,min(len(ids)-i,4)+1):
                    vocab.add(tuple(ids[i:i+length]))
    print("training",n,len(vocab),flush=True)
    return vocab


def chunks(ids):
    return [tuple(ids[i:i+4]) for i in range(0,len(ids),4)]


def prepare():
    DIR.mkdir(exist_ok=False)
    tok = tokenize()
    allowed = training(tok)
    vocab = sorted(allowed)
    # Store the fixed eligibility set before computing the requested development keys.
    (DIR/"allowed.json").write_text(json.dumps(vocab))
    all_keys = set()
    for task in TASKS:
        texts = (forum if task in FORUMS else dataset)(task)[1]
        for row in tok.encode_batch_fast(texts):
            all_keys.update(chunks(row.ids[1:-1]))
    keys = sorted(all_keys,key=lambda v:(len(v),v))
    print("needed",len(keys),"allowed",len(allowed&all_keys),flush=True)
    (DIR/"keys.json").write_text(json.dumps(keys))
    import torch
    import teacher as t
    if t.TEACHER_REV!=REV:
        raise ValueError("revision")
    tt,model = t.load_teacher(dtype=torch.float16)
    if any(tt.convert_ids_to_tokens(i)!=tok.id_to_token(i) for i in range(30522)):
        raise ValueError("id mismatch")
    pre = tt(t.QUERY_PREFIX,add_special_tokens=False)["input_ids"]
    dense = t.load_post_dense(t.SPEC)
    start = time.monotonic()
    blocks = []
    with torch.no_grad():
        for i in range(0,len(keys),256):
            sub = keys[i:i+256]
            size = max(map(len,sub))
            rows = [[tt.cls_token_id,*pre,*ids,tt.sep_token_id]+[tt.pad_token_id]*(size-len(ids)) for ids in sub]
            ids = torch.tensor(rows,device="mps")
            mask = torch.tensor([[1]*(2+len(pre)+len(s))+[0]*(size-len(s)) for s in sub],device="mps")
            h = model(input_ids=ids,attention_mask=mask).last_hidden_state
            v = t.pool_project_normalize(h,mask,"mean",dense).cpu().numpy()
            if not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-5):
                raise ValueError("vector norms")
            blocks.append(v)
            if i%5120==0:
                print(i,round(time.monotonic()-start,2),flush=True)
    np.save(DIR/"diagnostic.npy",np.vstack(blocks))
    rec = dict(training_keys=len(allowed),requested=len(keys),eligible=len(allowed&all_keys),
               inputs={s:sha(DIR/s) for s in ("allowed.json","keys.json","diagnostic.npy")},
               script=sha(__file__),teacher=REV,prompt=t.QUERY_PREFIX,torch=torch.__version__,
               precision="MPS fp16 with float32 output",teacher_code=sha("m7src/teacher.py"),
               overlap=sha("m24/overlap.json"))
    (DIR/"meta.json").write_text(json.dumps(rec,indent=2))
    print("complete",flush=True)


if __name__=="__main__":
    prepare()
