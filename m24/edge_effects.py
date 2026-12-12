"""D8. Query-conditioned diagnostic only. Never use these vectors for training."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from blocks import tokenize
from forums import FORUMS,forum
from prepare import ROOT,REV,sha,dataset,get_vectors
from words import FIT,DIGEST

OUT = ROOT/"diagnostic_only_edges"
NAMES = ("forward","reverse","symmetric","order","common")


def groups(ids,cont):
    row = []
    for token in ids[1:-1]:
        if cont[token] and row:
            row[-1] += (token,)
        else:
            row.append((token,))
    return row


def frequent(tok,cont):
    sample = ROOT/"compiled_rules/sample.npy"
    ref = json.loads(Path("m24/u18.json").read_text())
    if sha(FIT)!=DIGEST or sha(sample)!=ref["sample"] or ref["source"]!=DIGEST:
        raise ValueError("sample")
    texts = json.loads(FIT.read_text())
    counts = Counter()
    for e in tok.encode_batch_fast([texts[i] for i in np.load(sample)]):
        counts.update(g for g in groups(e.ids,cont) if len(g)==1 and tok.id_to_token(g[0]).isalpha())
    return set(sorted(counts,key=lambda k:(-counts[k],k))[:64])


def collect():
    import teacher as t
    import torch
    if t.TEACHER_REV!=REV or t.DEVICE!="mps" or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    OUT.mkdir(exist_ok=False)
    base = tokenize()
    cont = [base.id_to_token(i).startswith("##") for i in range(30522)]
    freq = frequent(base,cont)
    tok,model = t.load_teacher(dtype=torch.float16)
    dense = t.load_post_dense(t.SPEC)
    head = [tok.cls_token_id]+tok(t.QUERY_PREFIX,add_special_tokens=False)["input_ids"]
    rec = dict(script=sha(__file__),code=sha("m7src/teacher.py"),rev=REV,u18=sha("m24/u18.json"),
               freq=sorted(freq),prompt=t.QUERY_PREFIX,torch=torch.__version__,tasks={})
    @torch.no_grad()
    def forward(batch):
        w = max(map(len,batch))
        if w+len(head)+1>512:
            raise ValueError("too long")
        ids = [head+list(g)+[tok.sep_token_id]+[tok.pad_token_id]*(w-len(g)) for g in batch]
        x = torch.tensor(ids,device="mps")
        mask = (x!=tok.pad_token_id).long()
        h = model(input_ids=x,attention_mask=mask).last_hidden_state
        return t.pool_project_normalize(h,mask,"mean",dense).cpu().numpy()

    for task in ("squad","esci",*FORUMS):
        start = time.monotonic()
        texts = (forum if task in FORUMS else dataset)(task)[1]
        ref,meta = get_vectors("query_"+task)
        rows = [groups(e.ids,cont) for e in base.encode_batch_fast(texts)]
        if t.sha_texts(texts)!=meta["query_order"] or t.QUERY_PREFIX!=meta["prefix"] or not all(rows):
            raise ValueError("query order")
        probe = [sum(row,()) for row in rows[:256]]
        checks = []
        for n in (16,256):
            agree = float((forward(probe[:n])*ref[:n]).sum(1).min())
            if not agree>.999:
                raise ValueError("prompt check")
            checks.append(agree)
        vocab = {g for row in rows for g in row}
        for row in rows:
            for a,b in zip(row,row[1:]):
                vocab.update([a+b,b+a])
        keys = sorted(vocab,key=lambda g:(len(g),g))
        lookup = {k:i for i,k in enumerate(keys)}
        values = np.empty((len(keys),1024),"f")
        i = 0
        while i<len(keys):
            j = i+1
            while j<len(keys) and (j+1-i)*(len(head)+len(keys[j])+1)<=4096:
                j+=1
            values[i:j] = forward(keys[i:j])
            report = i//20000!=j//20000 or i==0
            i = j
            if report or i==len(keys):
                print(task,i,len(keys),time.monotonic()-start,torch.mps.driver_allocated_memory(),flush=True)
        np.testing.assert_allclose(np.linalg.norm(values,axis=1),1,atol=1.e-5)
        out = np.zeros((3,len(texts),1024),"f")
        used,total = 0,0
        for i,row in enumerate(rows):
            for a,b in zip(row,row[1:]):
                avg = .5*(values[lookup[a]]+values[lookup[b]])
                f = values[lookup[a+b]]-avg
                out[0,i]+=f
                out[1,i]+=values[lookup[b+a]]-avg
                total+=1
                if a in freq or b in freq:
                    out[2,i]+=f
                    used+=1
            out[:,i] /= 2*np.sqrt(max(1,len(row)-1))
        path = OUT/(task+".npy")
        with path.open("xb") as f:
            np.save(f,out)
        rec["tasks"][task] = dict(queries=meta["query_order"],checks=checks,teacher=meta["sha256"],
               seconds=time.monotonic()-start,n=len(keys),common=used,edges=total,sha=sha(path))
        print(task,rec["tasks"][task],flush=True)
        del values
    with (OUT/"meta.json").open("x") as f:
        json.dump(rec,f,indent=2)


def load(rec):
    from omit_input import PARENT
    from directions import norm
    from rule_scores import models
    from rules import flatten,predict
    from screen import TextEmbedding
    from word_repeat import digest
    info = json.loads((OUT/"meta.json").read_text())
    if (info["script"]!=sha(__file__) or info["rev"]!=REV or info["code"]!=sha("m7src/teacher.py")
        or info["u18"]!=sha("m24/u18.json") or digest(PARENT)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]):
        raise ValueError("probe mismatch")
    rec.update(label="Development pair coverage diagnostic. Cannot train or ship.",probe=info)
    compact = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(PARENT.resolve()),local_files_only=True)
    _,trees,_,tok = models()
    def encode(task,texts,z):
        m = info["tasks"][task]
        path = OUT/(task+".npy")
        if sha(path)!=m["sha"] or hashlib.sha256(b"".join(x.encode()+b"\0" for x in texts)).hexdigest()!=m["queries"]:
            raise ValueError("task")
        x = np.stack(list(compact.query_embed(texts,batch_size=64)))
        x += predict(trees["correction"],*flatten([e.ids for e in tok.encode_batch_fast(texts)]))
        f,r,c = np.load(path)
        out = dict(wp64_rules=norm(x))
        for a,b in zip(NAMES,(f,r,(f+r)/2,(f-r)/2,c),strict=True):
            out[a] = norm(x+b)
        return out
    return encode


if __name__=="__main__":
    if sys.argv[1]=="collect":
        collect()
    elif sys.argv[1]=="score":
        from probe_scores import evaluate
        evaluate("d8",load,[(n,b) for n in NAMES for b in ("wp64_rules","v1")]+[("forward","reverse")])
        with np.load("m24/d8.npz") as new,np.load("m24/compact_rule.npz") as ref:
            for task in ("squad","esci",*FORUMS):
                np.testing.assert_array_equal(new[task+"_wp64_rules"],ref[task+"_wp64_rules"])
    else:
        raise ValueError("mode")
