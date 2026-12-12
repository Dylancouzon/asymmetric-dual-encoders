"""B3 document-only verification. No queries, scoring or source downloads."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import beir_docs as docs
import beir_exact as exact
from transfer_docs import read,sha

OUT = Path("work/m24/b3")
ROOT = Path("m24")
CACHE = Path("work/m15/hub_vectors")
TASKS = ("scifact","nfcorpus","scidocs","trec-covid","fiqa","arguana","webis-touche2020",
         "cqadupstack","quora","nq")
NAMES = tuple(n for task in TASKS for n in exact.MEMBERS[task])
STUDIO = ROOT/"b3_studio.json"
REUSE = ROOT/"beir_reuse.json"


def check(condition,reason):
    if not condition:
        raise ValueError(reason)


def load(name):
    check(name in NAMES,"corpus outside B3")
    src = docs.pinned_corpora()[name]
    count = src["count"]
    reuse = read(REUSE)
    check(reuse["pins"]["order"]==sha(ROOT/"beir_order.json"),"order metadata")
    order = read(ROOT/"beir_order.json")[name]
    pins = read(STUDIO)
    check(set(NAMES)==set(pins)|{"fiqa","nq"} and len(pins)==19,"inventory")
    if name in ("fiqa","nq"):
        root = CACHE/name
        stamp = sha(CACHE/"manifest.json")
        item = reuse["data"][name]
        pin = item["cache"]
        check(stamp==reuse["pins"]["hub"] and pin==read(CACHE/"manifest.json")["datasets"][name]
              and item["minimum"]>.999 and item["ordered"]==order and pin["n_docs"]==count,"reused cache")
        for f in ("doc_ids.json","doc_vecs.npy"):
            check(sha(root/f)==pin[f],"matrix hash")
        d = np.load(root/"doc_vecs.npy",mmap_mode="r",allow_pickle=False)
        check(d.shape==(count,1024) and d.dtype==np.float16,"layout")
        for off in range(0,count,4096):
            x = d[off:off+4096]
            docs.validate(x,len(x),np.float16,1e-3)
    else:
        root = OUT/"index"/name
        stamp = sha(root/"manifest.json")
        check(stamp==pins[name],"B1 manifest")
        rec = read(root/"manifest.json")
        s = rec["spec"]
        check(rec["status"]=="COMPLETE" and rec["rows"]==count and s["source"]==src and
              s["corpus"]==name and s["pins"]==docs.SOURCE_HASH and s["teacher_pins"]==docs.TEACHER_HASH
              and s["teacher_revision"]==docs.io.REV and s["script"]==sha(docs.__file__)
              and s["helper"]==sha(docs.io.__file__) and s["compute"]=="float32" and s["max_length"]==512
              and s["prefix"]=="" and s["block_size"]==1024 and s["dim"]==1024 and s["pooling"]=="mean"
              and s["normalized"] and s["projection"]=="2_Dense_1024" and rec["ids_sha256"]==sha(root/"doc_ids.json"),
              "studio identity")
        pos = 0
        identity = docs.digest(s)
        d = np.empty((count,1024),np.float16)
        for part in rec["shards"]:
            p = root/"parts"/f"shard_{pos:08d}.npy"
            n = min(1024,count-pos)
            check(0<n==part["rows"] and pos==part["start"] and part["identity"]==identity
                  and sha(p)==part["sha256"],"shard identity")
            block = np.load(p,allow_pickle=False)
            docs.validate(block,n,np.float16,1e-3)
            d[pos:pos+n] = block
            pos+=n
        check(pos==count,"missing rows")
    ids = read(root/"doc_ids.json")
    check(hashlib.sha256(json.dumps(ids).encode()).hexdigest()==order[0],"historical ids")
    check(len(ids)==len(set(ids))==count and all(type(i)==str and i.strip() for i in ids),"id layout")
    if name in pins:
        for part in rec["shards"]:
            off = part["start"]
            check(docs.digest(ids[off:off+part["rows"]])==part["ids"],"row binding")
    return ids,d,dict(manifest=stamp,ids=order[0],vectors=hashlib.sha256(d).hexdigest(),count=count)


if __name__=="__main__":
    for task in sys.argv[1:] or NAMES:
        print(task,load(task)[2],flush=True)
