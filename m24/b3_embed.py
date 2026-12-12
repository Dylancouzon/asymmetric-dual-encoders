"""B3 extra document-only encoding, using the pinned B1 teacher on the local Mac."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import beir_docs as b
from b3_index import OUT,ROOT,check,sha,read
import b3_external as data
import b3_wands as wands

check(sha(ROOT/"b3_wands.py")=="9294a58d1333ace1225f127aadb0c894a02b74026b7aa2638112c80b6eeb76a1",
      "shopping loader changed")

PRIVATE = OUT/"extra"
NAMES = ("wands","finqa","humaneval","nevir","aila_statutes","aila_casedocs",
         "recare_rat2rev_en","recare_rev2rev_en")


def names():
    return NAMES


def guard(torch=None):
    check(shutil.disk_usage(OUT).free>6*2**30 and
          datetime.now(timezone.utc)<datetime(2026,12,13,17,41,tzinfo=timezone.utc),"resource guard")
    if torch is not None:
        check(torch.mps.driver_allocated_memory()<15*2**30,"MPS memory")


def raw(name):
    guard()
    check(name in NAMES,"panel")
    def event(state):
        with (OUT/"access.jsonl").open("a") as f:
            f.write(json.dumps(dict(ts=datetime.now(timezone.utc).isoformat(),dataset=name,
                                    pid=os.getpid(),argv=sys.argv[:2],state=state))+"\n")
    event("start")
    try:
        result = load_panel(name)
    except BaseException as exc:
        event("failed "+type(exc).__name__)
        raise
    event("validated")
    return result


def load_panel(name):
    if name=="wands":
        p = PRIVATE/"wands"
        z = wands.load(p)
        files = {k:sha(p/(k+".csv")) for k in wands.FILES}
    else:
        z = data.load(name,PRIVATE)
        files = data.hashes(name,PRIVATE)
    ids,docs,qids,queries,gold = z
    check(len(ids)==len(set(ids))==len(docs)>11 and len(qids)==len(set(qids))==len(queries)>0,
          "panel coverage")
    check(not set(ids).intersection(qids) and set(qids)==set(gold),"namespaces")
    check(all(type(x)==str and x.strip() for seq in (ids,docs,qids,queries) for x in seq),"input strings")
    available = set(ids)
    check(all(g and all(k in available and type(v)==int for k,v in g.items()) for g in gold.values()),
          "judgment join")
    return z,files


def bind(ids,texts):
    return dict(ids=b.digest(ids),texts=b.digest(texts),count=len(ids),teacher=b.TEACHER_HASH,
                revision=b.io.REV,batch=b.BATCH_TOKENS,length=b.MAX_LENGTH,precision="PyTorch float32 MPS to float16",
                scripts={p:sha(ROOT/p) for p in ("b3_embed.py","beir_docs.py","transfer_docs.py","b3_external.py",
                                                 "b3_external_pins.json","b3_wands.py")})


def folder(name):
    return PRIVATE/("recare_vectors" if name.startswith("recare_") else name+"_vectors")


def inputs(name):
    (ids,docs,qids,queries,gold),files = raw(name)
    p = folder(name)
    meta = read(p/"done.json")
    binding = bind(ids,docs)
    check(binding==meta["binding"] and min(meta["checks"])>.999 and len(meta["checks"])==2,"identity")
    d = np.empty((len(ids),1024),np.float16)
    check(len(meta["shards"])==(len(ids)+1023)//1024,"block count")
    for start,part in zip(range(0,len(ids),1024),meta["shards"],strict=True):
        shard = p/f"shard_{start:08d}.npy"
        check(shard.with_suffix(".json").exists(),"missing record")
        x,r,exists = b.checkpoint(shard,b.digest(binding),ids[start:start+1024],docs[start:start+1024],None)
        check(exists and r==part,"part")
        d[start:start+len(x)] = x
    provenance = dict(manifest=sha(p/"done.json"),count=len(ids),ids=binding["ids"],
                      vectors=hashlib.sha256(d).hexdigest())
    return ids,d,qids,queries,gold,provenance,files


def prepare(name,embed,torch):
    p = folder(name)
    if (p/"done.json").exists():
        inputs(name)
        print(name,"verified existing complete matrix",flush=True)
        return
    guard(torch)
    (ids,docs,*_),files = raw(name)
    p.mkdir(mode=0o700,parents=True,exist_ok=True)
    binding = bind(ids,docs)
    marker = p/"source.json"
    if not marker.exists():
        b.io.write(marker,dict(binding=binding,files=files))
    check(read(marker)==dict(binding=binding,files=files),"sources changed")
    start = time.monotonic()
    ref = []
    for n in (32,128):
        ref.append(embed(docs[:n]))
        guard(torch)
        print(name,len(ref[-1]),"smoke",round(time.monotonic()-start,2),flush=True)
    parts = []
    for lo in range(0,len(ids),1024):
        guard(torch)
        shard = p/f"shard_{lo:08d}.npy"
        args = (shard,b.digest(binding),ids[lo:lo+1024],docs[lo:lo+1024])
        block,rec,existing = b.checkpoint(*args,embed)
        if lo==0:
            agreement = [b.agreement(x,block) for x in ref]
            np.testing.assert_array_equal(block,b.checkpoint(*args,None)[0])
        parts.append(rec)
        guard(torch)
        print(name,lo+len(block),len(ids),"resume" if existing else "encoded",round(time.monotonic()-start,2),
              round(torch.mps.driver_allocated_memory()/2**30,2),flush=True)
        torch.mps.empty_cache()
    guard(torch)
    b.io.write(p/"done.json",dict(binding=binding,shards=parts,checks=agreement,torch=torch.__version__,
                                    machine=os.uname().machine))
    inputs(name)
    print(name,"complete",agreement,flush=True)


if __name__=="__main__":
    os.umask(0o077)
    PRIVATE.mkdir(mode=0o700,parents=True,exist_ok=True)
    guard()
    if sys.argv[1:]==["validate"]:
        for task in NAMES:
            panel,files = raw(task)
            print(task,len(panel[0]),len(panel[2]),sum(map(len,panel[-1].values())),flush=True)
    elif sys.argv[1:]==["encode"]:
        embed,torch,_ = b.load_teacher()
        for task in NAMES:
            prepare(task,embed,torch)
    else:
        raise ValueError("command")
