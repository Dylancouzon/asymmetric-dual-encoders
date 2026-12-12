"""G2. Diagnostic for short strings, excluding the motivating examples."""
from collections import defaultdict
from pathlib import Path
import re
import json
import hashlib
import sys
import numpy as np
import generalize as g
from fastzero_test import control
from public_words import N,read,sha,save
import public_eval as ev
from screen import exact
import prepare,forums

P = Path("m24/identifier_probe.json")


def digest(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def cases(texts,tok):
    docs = defaultdict(set)
    labels = {}
    for i,text in enumerate(texts):
        for s in re.findall(r"(?<!\w)[A-Za-z0-9]{2,12}(?!\w)",text):
            k = s.lower()
            if k in ("s3","k8s") or s.isdigit():
                continue
            docs[k].add(i)
            if not s.isalpha():
                labels[k] = "mixed"
            elif s.isupper() and len(s)<=6:
                labels[k] = "acronym"
    for family in ("mixed","acronym"):
        strings = sorted((k for k,v in labels.items() if v==family and 2<=len(docs[k])<=20),
                         key=lambda s:hashlib.sha256(s.encode()).digest())
        keys = [s for s,e in zip(strings,tok.encode_batch_fast(strings),strict=True)
                if len(e.ids)>=4 and 100 not in e.ids][:512]
        yield family,keys,[sorted(docs[k]) for k in keys]


def measure():
    full = g.frozen()
    shared = g.variant(full,True)
    v1 = control(False)
    result = dict(source=sha(__file__),helper=sha(g.__file__),parent=sha("m24/generalize.json"),tasks={})
    for task in ev.TASKS:
        d,_,_,_,meta = ev.load_task(task)
        ref,orig,_ = ev.receipt(task)
        docs = (forums.forum if task in forums.FORUMS else prepare.dataset)(task)[0]
        h = hashlib.sha256()
        for text in docs:
            h.update(text.encode("utf-8","surrogatepass")+b"\0")
        if h.hexdigest()!=meta["doc_order"] or meta!=orig:
            raise ValueError("document order")
        groups = result["tasks"][task] = dict(ref=ref)
        for family,q,gold in cases(docs,full.tok):
            if not q:
                groups[family] = dict(n=0)
                continue
            a = [full.encode(s,True) for s in q]
            used = np.asarray([any(i>=N for i in v[1]) for v in a])
            vectors = dict(v1=np.stack(list(v1.query_embed(q,batch_size=64))),
                           full=np.stack([v[0] for v in a]),shared=np.stack([shared.encode(s) for s in q]))
            np.testing.assert_array_equal(vectors["full"][~used],vectors["shared"][~used])
            records = {k:exact(v,d,gold) for k,v in vectors.items()}
            groups[family] = row = dict(n=len(q),identity=digest([q,gold]))
            for k,m in (("hit",used),("miss",~used)):
                r = row[k] = dict(n=int(m.sum()))
                if not m.any():
                    continue
                for name,(flags,scores) in records.items():
                    r[name] = dict(hit10=int(flags[m].any(1).sum()),mean=float(scores[m].mean()),
                                   packed=np.packbits(flags[m],axis=1).tobytes().hex())
                r["ideal"] = [min(10,len(gold[i])) for i in np.where(m)[0]]
                print(task,family,k,r["n"],[(name,r[name]["hit10"],round(r[name]["mean"],4))
                    for name in vectors],flush=True)
    return result


def verify(r):
    if r["source"]!=sha(__file__) or r["parent"]!=sha("m24/generalize.json"):
        raise ValueError("provenance")
    for t in ev.TASKS:
        for f in ("mixed","acronym"):
            row = r["tasks"][t][f]
            if not row["n"]:
                continue
            if row["hit"]["n"]+row["miss"]["n"]!=row["n"]:
                raise ValueError("split")
            for k in ("hit","miss"):
                item = row[k]
                if not item["n"]:
                    continue
                for name in ("v1","full","shared"):
                    p = item[name]
                    flags = np.unpackbits(np.frombuffer(bytes.fromhex(p["packed"]),dtype="u1")).reshape(item["n"],16)
                    w = np.log(2)/np.log(np.arange(2,12))
                    if flags[:,10:].any() or flags.any(1).sum()!=p["hit10"] or (flags.sum(1)>item["ideal"]).any():
                        raise ValueError("counts")
                    np.testing.assert_allclose(((flags[:,:10]*w).sum(1)/w.cumsum()[np.array(item["ideal"])-1]).mean(),
                                               p["mean"],atol=1e-12,rtol=0)
    print("verified identifier probe")


if __name__=="__main__":
    if not sys.argv[1:]:
        result = measure()
        verify(result)
        save(P,result)
    else:
        verify(read(P))
