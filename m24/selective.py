"""U4. Offline full-batch updates to the original int8 Constella Zero rows."""
import json
import time

import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from judgments import CACHE
from universal import BASE, LEX, TOK, compile_models, sha

TEMP, SEED = .05, 20261211


def inputs():
    rec = json.loads((CACHE/"meta.json").read_text())
    for name,digest in [("questions.json",rec["questions"]), ("pairs.npy",rec["pairs"]),
                        ("queries.npy",rec["queries"]["sha"]), ("titles.npy",rec["titles"]["sha"])]:
        if sha(CACHE/name)!=digest:
            raise ValueError(name)
    if rec["tokenizer"]!=TOK or rec["script"]!=sha("m24/judgments.py"):
        raise ValueError("cache provenance")
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    texts = json.loads((CACHE/"questions.json").read_text())
    ids,ptr = [],[0]
    for e in tok.encode_batch_fast(texts):
        ids.extend(e.ids)
        ptr.append(len(ids))
    x = csr_matrix((np.ones(len(ids),"f"),ids,ptr),shape=(len(texts),30522))
    x.sum_duplicates()
    np.sqrt(x.data,out=x.data)
    query,pos,neg = np.load(CACHE/"pairs.npy").T
    docs = np.load(CACHE/"titles.npy")
    teacher = np.load(CACHE/"queries.npy")
    if not (len(query)==rec["n_pairs"] and x.shape[0]==len(teacher)==rec["n_queries"]
            and np.array_equal(np.unique(query),np.arange(len(teacher)))
            and len(docs)==rec["n_documents"] and min(pos.min(),neg.min())>=0
            and max(pos.max(),neg.max())<len(docs) and (pos!=neg).all()):
        raise ValueError("pair integrity")
    return rec,x,query,docs[pos]-docs[neg],teacher


def unit(x):
    length = np.linalg.norm(x,axis=1,keepdims=True)
    if not (length>1e-8).all():
        raise ValueError("degenerate row")
    return x/length,length


def logits(q,index,diff):
    return np.einsum("ij,ij->i",q[index],diff)/TEMP


def gradient(x,w,index,diff,mask,targets):
    q,length = unit(x@w)
    scores = logits(q,index,diff)
    pred = expit(scores)
    coeff = (pred-1+mask*(pred-targets))/(len(pred)*TEMP)
    # Sparse incidence sums every judged pair into its query before the pooling Jacobian.
    scatter = csr_matrix((coeff,(index,np.arange(len(index)))),shape=(len(q),len(index)))
    g = scatter@diff
    g = (g-q*(q*g).sum(1,keepdims=True))/length
    return x.T@g


def masks(z,t):
    useful = (z<0)&(t>0)
    random = np.random.default_rng(SEED).permutation(useful)
    prob = expit(t)
    return dict(labels=(np.zeros_like(useful),prob),every=(np.ones_like(useful),prob),
                selective=(useful,prob),random=(random,prob),replay=(useful,np.ones_like(prob)))


def variants(w,record):
    rec,x,idx,diff,teacher = inputs()
    z = logits(unit(x@w)[0],idx,diff)
    t = logits(teacher,idx,diff)
    arms = masks(z,t)
    counts = dict(v1_wrong=int((z<0).sum()),teacher_wrong=int((t<0).sum()),
                  teacher_fixes=int(((z<0)&(t>0)).sum()),teacher_breaks=int(((z>0)&(t<0)).sum()))
    print("training pairs",counts,flush=True)
    freq = np.asarray(x.power(2).sum(axis=0)).ravel()
    active = (freq>0)&(np.arange(len(w))>=LEX.start)
    pre = np.where(active,1/np.sqrt(np.maximum(1,freq)),0)[:,None]
    grad = gradient(x,w,idx,diff,*arms["labels"])*pre
    lr = float(.0125*np.linalg.norm(w[active])/np.linalg.norm(grad))
    radius = .10*np.linalg.norm(w,axis=1,keepdims=True)
    record.update(data=rec,training=sha(__file__),diagnostic=counts,steps=4,lr=lr,
                  temperature=TEMP,seed=SEED,active_rows=int(active.sum()),runs={})
    for name,(mask,targets) in arms.items():
        start = time.monotonic()
        a = w.copy()
        for _ in range(4):
            grad = gradient(x,a,idx,diff,mask,targets)
            move = a-w-lr*pre*grad
            a = w+move*np.minimum(1,radius/np.maximum(1e-8,np.linalg.norm(move,axis=1,keepdims=True)))
        if not np.array_equal(a[~active],w[~active]) or not np.isfinite(a).all():
            raise ValueError("invalid update")
        final = logits(unit(x@a)[0],idx,diff)
        record["runs"][name] = dict(extra_pairs=int(mask.sum()),
            drift=float(np.linalg.norm((a-w)[active])/np.linalg.norm(w[active])),
            train_wrong_before_export=int((final<0).sum()))
        print(name,record["runs"][name],round(time.monotonic()-start,2),flush=True)
        yield name,a[LEX]


if __name__=="__main__":
    compile_models("u4",variants)
