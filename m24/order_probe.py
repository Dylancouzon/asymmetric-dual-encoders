"""D5. Is a canonical order of the exact input bag sufficient for the full teacher?"""
import json
from pathlib import Path
import time
import numpy as np

from blocks import tokenize
from prepare import ROOT, REV, sha, get_vectors, dataset
from forums import FORUMS, forum

OUT = ROOT/"order_probe"
SEED = 20261211


def reorder(seq,rank,continuation,words):
    groups = []
    for v in seq:
        if groups and words and continuation[v]:
            groups[-1].append(v)
        else:
            groups.append([v])
    groups.sort(key=lambda g:tuple(rank[i] for i in g))
    out = [v for g in groups for v in g]
    if sorted(out)!=sorted(seq):
        raise ValueError("changed token multiset")
    return out


def run():
    import teacher as t
    import torch
    if t.TEACHER_REV!=REV or t.DEVICE!="mps" or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    OUT.mkdir(exist_ok=False)
    base = tokenize()
    tok,model = t.load_teacher(dtype=torch.float16)
    dense = t.load_post_dense(t.SPEC)
    prefix = tok(t.QUERY_PREFIX,add_special_tokens=False)["input_ids"]
    rank = np.random.default_rng(SEED).permutation(tok.vocab_size)
    continuation = [s.startswith("##") for s in tok.convert_ids_to_tokens(list(range(tok.vocab_size)))]
    info = dict(script=sha(__file__),teacher=sha("m7src/teacher.py"),rev=REV,seed=SEED,
                torch=torch.__version__,prefix=t.QUERY_PREFIX,tasks={})

    @torch.no_grad()
    def forward(rows):
        length = max(map(len,rows))
        ids = torch.tensor([r+[tok.pad_token_id]*(length-len(r)) for r in rows],device="mps")
        mask = torch.tensor([[1]*len(r)+[0]*(length-len(r)) for r in rows],device="mps")
        h = model(input_ids=ids,attention_mask=mask).last_hidden_state
        return t.pool_project_normalize(h,mask,"mean",dense).cpu().numpy()

    for task in ("squad","esci",*FORUMS):
        start = time.monotonic()
        _,texts,_,_,_ = (forum if task in FORUMS else dataset)(task)
        teacher,meta = get_vectors("query_"+task)
        if t.sha_texts(texts)!=meta["query_order"] or meta["prefix"]!=t.QUERY_PREFIX:
            raise ValueError("teacher inputs")
        q = tok([t.QUERY_PREFIX+s for s in texts],truncation=True,max_length=512)["input_ids"]
        head = [tok.cls_token_id,*prefix]
        if any(row[:len(head)]!=head or row[-1]!=tok.sep_token_id for row in q):
            raise ValueError("prompt markers")
        body = [row[len(head):-1] for row in q]
        bags = [e.ids[1:-1] for e in base.encode_batch_fast(texts)]
        diff = [i for i,(a,b) in enumerate(zip(body,bags,strict=True)) if a!=b]
        if any(body[i]!=bags[i][:len(body[i])] or len(q[i])!=512 for i in diff):
            raise ValueError("unexpected token mismatch")
        probe = np.arange(min(64,len(q)))
        cos = np.sum(forward(q[:len(probe)])*teacher[probe],axis=1)
        if cos.min()<.999:
            raise ValueError("control mismatch")
        stats = info["tasks"][task] = dict(n=len(q),truncated=len(diff),teacher=meta["sha256"],
                                            min_control_cosine=float(cos.min()),files={})
        print(task,stats,flush=True)
        for name,words in (("bag",False),("words",True)):
            rows = [head+reorder(b,rank,continuation,words)+[tok.sep_token_id] for b in body]
            order = np.argsort(list(map(len,rows)),kind="stable")
            out = np.empty_like(teacher)
            i = 0
            while i<len(rows):
                j = i+1
                while j<len(rows) and (j+1-i)*len(rows[order[j]])<=4096:
                    j+=1
                idx = order[i:j]
                out[idx] = forward([rows[k] for k in idx])
                i = j
            if not np.allclose(np.linalg.norm(out,axis=1),1,atol=1.e-5):
                raise ValueError("invalid output")
            path = OUT/(task+"_"+name+".npy")
            np.save(path,out)
            stats["files"][name] = sha(path)
            print(task,name,len(rows),time.monotonic()-start,flush=True)
    with (OUT/"meta.json").open("x") as f:
        json.dump(info,f,indent=2)


if __name__=="__main__":
    run()
