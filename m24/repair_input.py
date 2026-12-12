"""G8. Query-only test for high-confidence edits with protected known words."""
from functools import lru_cache
from pathlib import Path
import re
import sys
import time
import numpy as np
from public_encoder import normalized
from public_words import N,read,sha
import generalize as g
import public_eval as ev
import query_noise as noise

TAG = "repair_input"
ROOT = Path("m24")
KINDS = ("original","swap","space","combined")
PATTERN = re.compile(r"(?<![\w./-])[a-z]{5,24}(?![\w./-])")


def dictionary(full):
    a = full.arrays
    vocabulary = {s:int(a["features"][i,6]) for s,i in full.tok.get_vocab().items()
                  if s.isascii() and s.isalpha() and s.islower()}
    ptr = a["ptr"]
    for i in range(0,len(ptr)-1,8192):
        raw = [a["piece"][ptr[j]:ptr[j+1]].tolist() for j in range(i,min(i+8192,len(ptr)-1))]
        for j,w in enumerate(full.tok.decode_batch(raw),i):
            if w in vocabulary:
                raise ValueError("duplicate")
            if w.isalpha():
                vocabulary[w] = int(a["features"][N+j,6])
    return vocabulary


def correct(words):
    @lru_cache(maxsize=65536)
    def one(s):
        if s in words:
            return s
        candidates = []
        for i in range(len(s)-1):
            w = s[:i]+s[i+1]+s[i]+s[i+2:]
            if words.get(w,0)>=32:
                candidates.append((words[w]/32,w))
        for i in range(3,len(s)-2):
            a,b = s[:i],s[i:]
            n = min(words.get(a,0),words.get(b,0))
            if n>=128:
                candidates.append((n/128,a+" "+b))
        if not candidates:
            return s
        candidates.sort(reverse=True)
        return candidates[0][1] if len(candidates)==1 or candidates[0][0]>=4*candidates[1][0] else s

    def repair(text):
        return PATTERN.sub(lambda m:one(m[0]),text)
    return repair


def bind(rec):
    ref = read(ROOT/"query_noise.json")
    if (sha(noise.__file__)!=ref["source"] or sha(ROOT/"query_noise.npz")!=ref["paired"] or
        sha(g.__file__)!=read(ROOT/"generalize.json")["script"]):
        raise ValueError("parent")
    rec.update(parent=sha(ROOT/"query_noise.json"),source=sha(__file__),helper=sha(g.__file__))


def load(rec):
    start = time.monotonic()
    bind(rec)
    full = g.frozen()
    words = dictionary(full)
    repair = correct(words)
    rec.update(words=len(words),edits={})
    def encode(t,texts,_):
        out = {}
        data = rec["edits"][t] = {}
        for k in KINDS:
            seq = texts if k=="original" else [noise.edits(s)[noise.KINDS.index(k)] for s in texts]
            old,new = [],[]
            n = 0
            for s in seq:
                x = full.encode(s)
                v = repair(s)
                y = x
                if v!=s:
                    n+=1
                    y = normalized(x+3*full.encode(v))
                old.append(x)
                new.append(y)
            out[k] = np.stack(old)
            out[k+"_fix"] = np.stack(new)
            data[k] = n
            print(t,k,n,time.monotonic()-start,flush=True)
            if time.monotonic()-start>180:
                raise TimeoutError("G8")
        return out
    return encode


def verify():
    ev.verify(TAG)
    rec = read(ROOT/(TAG+".json"))
    check = {}
    bind(check)
    if any(rec[k]!=v for k,v in check.items()):
        raise ValueError("code")
    w = 1/np.log2(np.arange(2,12))
    with np.load(ROOT/"query_noise.npz") as ref,np.load(ROOT/(TAG+".npz")) as cur:
        for t in ev.TASKS:
            for k in KINDS:
                key = t+"_"+k
                np.testing.assert_array_equal(cur[key],ref[key+"_v2"])
                def dcg(name):
                    return np.unpackbits(cur[name],axis=1)[:,:10]@w
                diff = dcg(key+"_fix")-dcg(key)
                print(t,k,int((diff>0).sum()),int((diff<0).sum()),flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        ev.evaluate(TAG,load,[(k+"_fix",k) for k in KINDS]+[("original_fix","v1")])
    verify()
