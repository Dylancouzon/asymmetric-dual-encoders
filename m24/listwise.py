"""U5. Selective distillation over full lists of training paragraphs."""
import json
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import softmax
from tokenizers import Tokenizer

from paragraphs import BANK
from selective import SEED, TEMP, unit
from universal import BASE, LEX, TOK, compile_models, sha


def load():
    rec = json.loads((BANK/"meta.json").read_text())
    if rec["script"]!=sha("m24/paragraphs.py") or rec["tokenizer"]!=TOK:
        raise ValueError("cache mismatch")
    for name,digest in [("queries.npy",rec["queries"]["sha"]),("docs.npy",rec["docs"]["sha"]),
                        ("pairs.json",rec["pairs"])]:
        if sha(BANK/name)!=digest:
            raise ValueError(name)
    queries,labels = json.loads((BANK/"pairs.json").read_text())
    docs = np.load(BANK/"docs.npy")
    teacher = np.load(BANK/"queries.npy")
    if not (len(queries)==len(labels)==len(teacher) and min(labels)>=0 and max(labels)<len(docs)):
        raise ValueError("bad labels")
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    ids,ptr = [],[0]
    for e in tok.encode_batch_fast(queries):
        ids.extend(e.ids)
        ptr.append(len(ids))
    x = csr_matrix((np.ones(len(ids),"f"),ids,ptr),shape=(len(queries),30522))
    x.sum_duplicates()
    np.sqrt(x.data,out=x.data)
    return rec,x,np.asarray(labels),docs,teacher


def gradient(x,w,docs,hard,soft,hard_weight,soft_weight):
    q,length = unit(x@w)
    pred = softmax((q@docs.T)/TEMP,axis=1)@docs
    g = ((pred-hard)*hard_weight[:,None]+(pred-soft)*soft_weight[:,None])/(len(q)*TEMP)
    return x.T@((g-(q*g).sum(1,keepdims=True)*q)/length)


def variants(w,record):
    rec,x,y,docs,teacher = load()
    scores = teacher@docs.T
    stella_ok = scores.argmax(1)==y
    zero_ok = (unit(x@w)[0]@docs.T).argmax(1)==y
    fix = stella_ok&~zero_ok
    yes = np.ones(len(y),"f")
    no = np.zeros(len(y),"f")
    arms = dict(labels=(yes,no),every=(yes,yes),selective=(yes,fix),
                random=(yes,np.random.default_rng(SEED).permutation(fix)),
                replay=(yes+fix,no),teacher_only=(no,yes))
    hard = docs[y]
    soft = softmax(scores/TEMP,axis=1)@docs
    counts = dict(v1_wrong=int((~zero_ok).sum()),teacher_wrong=int((~stella_ok).sum()),
                  teacher_fixes=int(fix.sum()),teacher_breaks=int((zero_ok&~stella_ok).sum()))
    print("training",counts,flush=True)
    freq = np.asarray(x.power(2).sum(axis=0)).ravel()
    active = (freq>0)&(np.arange(len(w))>=LEX.start)
    pre = np.where(active,1/np.sqrt(np.maximum(1,freq)),0)[:,None]
    g = gradient(x,w,docs,hard,soft,yes,no)*pre
    lr = float(.0125*np.linalg.norm(w[active])/np.linalg.norm(g))
    radius = .1*np.linalg.norm(w,axis=1,keepdims=True)
    record.update(data=rec,training=sha(__file__),shared=sha("m24/selective.py"),diagnostic=counts,
                  lr=lr,steps=4,seed=SEED,temperature=TEMP,active_rows=int(active.sum()),runs={})
    for name,(h,s) in arms.items():
        start = time.monotonic()
        a = w.copy()
        for _ in range(4):
            move = a-w-lr*pre*gradient(x,a,docs,hard,soft,h,s)
            a = w+move*np.minimum(1,radius/np.maximum(1e-8,np.linalg.norm(move,axis=1,keepdims=True)))
        if not np.array_equal(a[~active],w[~active]) or not np.isfinite(a).all():
            raise ValueError("invalid update")
        correct = (unit(x@a)[0]@docs.T).argmax(1)==y
        record["runs"][name] = dict(teacher_queries=int(s.sum()),hard_weight_sum=int(h.sum()),
            drift=float(np.linalg.norm((a-w)[active])/np.linalg.norm(w[active])),
            train_wrong_before_export=int((~correct).sum()))
        print(name,record["runs"][name],round(time.monotonic()-start,2),flush=True)
        yield name,a[LEX]


if __name__=="__main__":
    compile_models("u5",variants)
