"""Paired predictive stress test on development queries. No training."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import numpy as np
import public_eval as ev
from fastzero_test import LocalTextEmbedding, checked, control, sources
from public_words import N,sha,read

KINDS = ("swap","space","ticket","paste","combined")
TAG = "query_noise"
ROOT = Path("m24")


def fingerprint(kind,text):
    return hashlib.sha256((kind+"\0"+text).encode()).hexdigest()


def edits(s):
    def pick(k,choices):
        return choices[int(fingerprint(k,s),16)%len(choices)] if choices else None
    j = pick("swap",[i for m in re.finditer("[A-Za-z]{4,}",s)
                     for i in range(m.start()+1,m.end()-2) if s[i]!=s[i+1]])
    swap = s if j is None else s[:j]+s[j+1]+s[j]+s[j+2:]
    i = pick("space",[m.start() for m in re.finditer(r"(?<=[A-Za-z0-9]) (?=[A-Za-z0-9])",s)])
    drop = lambda t:t if i is None else t[:i]+t[i+1:]
    suffix = " [ticket #"+fingerprint("ticket",s)[:8].upper()+"]"
    paste = ("Hello, I am trying to find some information and could use your help. "
             "Here is the original question from the customer:\n"+s+
             "\nPlease let me know if you need anything else from me. Thanks in advance for your time.")
    return swap,drop(s),s+suffix,paste,drop(swap)+suffix


def run():
    start = time.monotonic()
    def loader(rec):
        ref = read(ROOT/"d19.json")
        if checked()!=ref["conversion"] or sources()!=ref["scripts"]:
            raise ValueError("D19")
        obj = LocalTextEmbedding().model._native
        v1 = control(False)
        rec.update(source=sha(__file__),d19=sha(ROOT/"d19.json"),u57=sha(ROOT/"u57.json"),inputs={})
        def encode(task,texts,_):
            rec["inputs"][task] = {}
            vals = {}
            for key,seq in zip(("original",*KINDS),(texts,*zip(*(edits(s) for s in texts))),strict=True):
                seq = list(seq)
                if time.monotonic()-start>600:
                    raise TimeoutError("stress test")
                if key!="original":
                    vals[key+"_v1"] = np.stack(list(v1.query_embed(seq,batch_size=64)))
                rows = []
                used = bypass = 0
                for text in seq:
                    v,seg,*_ = obj.encode(text,inspect=True)
                    rows.append(v)
                    used += any(k>=N for k in seg[1:-1])
                    bypass += len(set(seg[1:-1]))>32
                vals[key+"_v2"] = np.stack(rows)
                rec["inputs"][task][key] = dict(
                    changed=sum(x!=y for x,y in zip(seq,texts,strict=True)),n=len(seq),
                    used=used,bypass=bypass,texts=hashlib.sha256(json.dumps(seq).encode()).hexdigest())
                print(task,key,round(time.monotonic()-start,2),flush=True)
            for key in KINDS:
                # Vector differences are not queries. Use the paired scores for interactions below.
                if not np.isfinite(vals[key+"_v2"]).all():
                    raise ValueError(key)
            return vals
        return encode
    contrasts = [("original_v2","v1")]
    for k in KINDS:
        contrasts.extend([(k+"_v2",k+"_v1"),(k+"_v1","v1"),(k+"_v2","original_v2")])
    ev.evaluate(TAG,loader,contrasts)


def check():
    ev.verify(TAG)
    r = read(ROOT/(TAG+".json"))
    if (sha(__file__)!=r["source"] or sha(ROOT/"u57.json")!=r["u57"] or sha(ROOT/"d19.json")!=r["d19"]
            or sha(ROOT/"u57.npz")!=read(ROOT/"u57.json")["paired"]):
        raise ValueError("sources")
    rng = np.random.default_rng(ev.SEED)
    boots,means = [],[]
    with np.load(ROOT/"u57.npz") as prev,np.load(ROOT/(TAG+".npz")) as f:
        for t in ev.TASKS:
            np.testing.assert_array_equal(prev[t+"_terms2"],f[t+"_original_v2"])
            _,_,control = ev.receipt(t)
            weight = 1/np.log2(np.arange(2,12))
            def score(name):
                p = control["v1"] if name=="v1" else f[t+"_"+name]
                return np.unpackbits(p,axis=1)[:,:10]@weight/weight.cumsum()[control["ideal_count"].astype(int)-1]
            clean = score("original_v2")-score("v1")
            change = np.stack([score(k+"_v2")-score(k+"_v1")-clean for k in KINDS],axis=1)
            means.append(change.mean(0))
            boots.append(ev.bootstrap(t,control["qids"].tolist(),change,rng)[1])
    ci = np.percentile(np.mean(boots,axis=0),[2.5,97.5],axis=0)
    for j,k in enumerate(KINDS):
        delta = r["changes"][k+"_v2 minus "+k+"_v1"]
        print(k,"delta",np.round(delta,5),"interaction",np.round([np.mean(means,axis=0)[j],*ci[:,j]],5),
              "changed",sum(v[k]["changed"] for v in r["inputs"].values()),
              "bypassed",sum(v[k]["bypass"] for v in r["inputs"].values()))


if __name__=="__main__":
    if not sys.argv[1:]:
        run()
    check()
