"""G11. Conditional shopping retrieval on original user inputs. Development only."""
from collections import defaultdict
import hashlib
import json
import time
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import prepare
from public_words import STELLA,read,save,sha

OUT = Path("work/m24/shop_edits")
ROOT = Path("m24")
FILE = ROOT/"shop_edits.json"


def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False).encode()).hexdigest()


def cohort():
    import repair_input as g8
    g8.bind({})
    if sha(g8.__file__)!=read(ROOT/"repair_input.json")["source"]:
        raise ValueError("rule changed")
    parent = g8.g.frozen()
    fix = g8.correct(g8.dictionary(parent))
    paths = sorted(prepare.ESCI.glob("test-*.parquet"))
    queries,rows = {},defaultdict(list)
    files = {str(p.relative_to(prepare.HUB)):sha(p) for p in paths}
    if (len(files)!=4 or files!=g8.ev.receipt("esci")[1]["sources"]
        or sha(prepare.__file__)!=read(ROOT/"repair_input.json")["scripts"]["prepare"]):
        raise ValueError("source files")
    cols = ["query_id","query","product_id","product_title","esci_label"]
    for path in paths:
        data = pq.read_table(path,columns=cols,filters=[("product_locale","=","us")])
        for r in data.to_pylist():
            k = str(r["query_id"])
            if queries.setdefault(k,r["query"])!=r["query"]:
                raise ValueError("inconsistent query")
            if (r["product_title"] or "").strip():
                rows[k].append((r["product_id"],r["product_title"],r["esci_label"]))
    order = sorted(queries,key=lambda k:hashlib.sha256(k.encode()).digest())
    if set(order[:1024])!=set(g8.ev.receipt("esci")[2]["qids"].tolist()):
        raise ValueError("original split")
    active = [k for k in order[1024:] if fix(queries[k])!=queries[k]]
    eligible = [k for k in active if any(y=="Exact" for d,s,y in rows[k])]
    pick = eligible[:512]
    products = {}
    for k in pick:
        for d,s,y in rows[k]:
            products[d] = min(products.get(d,s),s)
    ids = sorted(products)
    index = {k:i for i,k in enumerate(ids)}
    gold = [sorted({index[d] for d,s,y in rows[k] if y=="Exact"}) for k in pick]
    texts = [queries[k] for k in pick]
    after = [fix(s) for s in texts]
    docs = [products[k] for k in ids]
    rec = dict(source=sha(__file__),files=files,rule=sha(ROOT/"repair_input.json"),n=len(order)-1024,
               active=len(active),eligible=len(eligible),selected=len(texts),products=len(docs),
               doc_order=digest([ids,docs]),panel=digest([pick,texts,after,gold]),texts=digest(docs))
    return rec,docs,texts,after,gold,parent


def embed():
    import teacher as t
    import torch
    rec = read(OUT/"input.json")
    docs = read(OUT/"texts.json")
    if (STELLA!=t.TEACHER_REV or t.DEVICE!="mps" or t.DOC_PREFIX or t.SPEC.pooling!="mean" or
        t.SPEC.post_dense!="2_Dense_1024" or rec["source"]!=sha(__file__) or digest(docs)!=rec["texts"]):
        raise ValueError("teacher or data")
    start = time.monotonic()
    def batch(text):
        b = t.encode(text,prefix="",batch_tokens=4096,dtype=torch.float16)
        if b.shape!=(len(text),1024) or not np.allclose(np.linalg.norm(b,axis=1),1.,atol=1.e-5):
            raise ValueError("vectors")
        print("batch",len(text),round(time.monotonic()-start,2),torch.mps.driver_allocated_memory(),flush=True)
        if time.monotonic()-start>300 or torch.mps.driver_allocated_memory()>11*2**30:
            raise TimeoutError("budget")
        return b
    first = batch(docs[:32])
    second = batch(docs[:256])
    path = OUT/"vectors.npy"
    checkpoint = dict(input=sha(OUT/"input.json"),teacher=sha("m7src/teacher.py"),model=STELLA,
                      precision="fp16 MPS",torch=torch.__version__,parts=[])
    blocks = []
    for i in range(0,len(docs),512):
        file = OUT/f"block{i}.npy"
        if not file.exists():
            x = batch(docs[i:i+512])
            with file.open("xb") as f:
                np.save(f,x)
            save(file.with_suffix(".json"),dict(input=checkpoint["input"],digest=sha(file),teacher=checkpoint["teacher"]))
        if read(file.with_suffix(".json"))!=dict(input=checkpoint["input"],digest=sha(file),teacher=checkpoint["teacher"]):
            raise ValueError("block")
        blocks.append(np.load(file))
        checkpoint["parts"].append(sha(file))
    d = np.vstack(blocks)
    checkpoint["agreement"] = min(float((d[:len(x)]*x).sum(1).min()) for x in (first,second))
    if checkpoint["agreement"]<.999 or d.shape!=(len(docs),1024):
        raise ValueError("alignment")
    with path.open("xb") as f:
        np.save(f,d)
    checkpoint["vectors"] = sha(path)
    save(OUT/"done.json",checkpoint)


def scores(rec):
    from screen import exact
    from public_encoder import normalized
    from fastzero_test import control
    meta,docs,q,v,gold,parent = cohort()
    done = read(OUT/"done.json")
    if (meta!=read(OUT/"input.json") or sha(OUT/"input.json")!=done["input"] or
        done["vectors"]!=sha(OUT/"vectors.npy") or done["model"]!=STELLA):
        raise ValueError("identity")
    d = np.load(OUT/"vectors.npy")
    x = np.stack([parent.encode(s) for s in q])
    y = normalized(x+3*np.stack([parent.encode(s) for s in v]))
    rec.update(data=meta,encoder=done,ideal=[min(len(g),10) for g in gold],packed={},means={})
    for k,z in dict(v1=np.stack(list(control(False).query_embed(q,batch_size=64))),full=x,fix=y).items():
        flags,values = exact(z,d,gold)
        rec["packed"][k] = np.packbits(flags,axis=1).tobytes().hex()
        rec["means"][k] = float(values.mean())


def summary(r):
    if r["data"]["source"]!=sha(__file__):
        raise ValueError("code")
    n = r["data"]["selected"]
    w = 1/np.log2(np.arange(2,12))
    scores = {}
    for k,data in r["packed"].items():
        flags = np.unpackbits(np.frombuffer(bytes.fromhex(data),dtype="u1")).reshape(n,16)
        if flags[:,10:].any() or (flags.sum(1)>r["ideal"]).any():
            raise ValueError("rank")
        scores[k] = (flags[:,:10]@w)/w.cumsum()[np.array(r["ideal"])-1]
        np.testing.assert_allclose(scores[k].mean(),r["means"][k],rtol=0,atol=1.e-12)
    picks = np.random.default_rng(20261211).integers(n,size=(5000,n))
    out = {}
    for a,b in (("fix","full"),("fix","v1"),("full","v1")):
        delta = scores[a]-scores[b]
        out[a+" minus "+b] = dict(mean=float(delta.mean()),interval=np.percentile(delta[picks].mean(1),[2.5,97.5]).tolist(),
                                  wins=int((delta>0).sum()),losses=int((delta<0).sum()))
    return out


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        meta,docs,*_ = cohort()
        OUT.mkdir(mode=0o700,exist_ok=False)
        save(OUT/"input.json",meta)
        save(OUT/"texts.json",docs)
        print(meta)
    elif sys.argv[1]=="embed":
        embed()
    elif sys.argv[1]=="score":
        r = dict(label="Development only. Triggered shopping queries, pooled subset of titles.")
        scores(r)
        r["changes"] = summary(r)
        save(FILE,r)
        print(r["means"],r["changes"])
    elif sys.argv[1]=="verify":
        r = read(FILE)
        if r["changes"]!=summary(r):
            raise ValueError("replay")
        print("verified")
    else:
        raise ValueError("command")
