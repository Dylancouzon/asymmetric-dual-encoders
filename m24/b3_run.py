"""Frozen paired query scoring. Run from repository root against private B3 inputs only."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import numpy as np
import beir_exact as ex
import b3_index as ix
import b3_verify as audit
from b3_index import OUT,ROOT,check,read,sha
from public_words import tokenizer,MODELS,save
from compact_zero import CompactEmbedding
from fastzero_test import control
from fastzero import N
from generalize import frozen
from transfer import bags,TRAIN,DEV

DEADLINE = datetime(2026,12,13,17,42,tzinfo=timezone.utc)
ARMS = ("v1","full","compact")
LOCK = {
    "d19.json":"0bfa4759a3922c210f545c52385e47d74dddca0dcd73f2b8c632fec38ba6dd80",
    "compact_build.json":"e2ee647520810baf9ab34634952233529756cd08ed6a85e6dd30102e1919a1ee",
    "u57.json":"0d8b1f7acf732d6c79c30c0db51fde720dae232654ee9959c75e564427ee7703"
}


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def guard():
    check(datetime.now(timezone.utc)<DEADLINE and shutil.disk_usage(OUT).free>6*2**30,"time or disk limit")


def sources(suite):
    scripts = "b3_run b3_verify b3_index beir_exact beir_docs transfer_docs transfer transfer_data fastzero fastzero_test generalize term_native compact_zero public_words"
    files = [n+".py" for n in scripts.split()]+list(LOCK)+["transfer_pins.json","beir_documents.json"]
    if suite=="known":
        files += ["b3_inputs.py","b3_pins.json","b3_studio.json","beir_reuse.json","beir_order.json"]
    elif suite=="external":
        files += ["b3_external.py","b3_external_pins.json","b3_embed.py"]
    hashes = {name:sha(ROOT/name) for name in files}
    check(all(hashes[k]==h for k,h in LOCK.items()),"frozen builds")
    return dict(files=hashes,arms=list(ARMS),v1=MODELS,train=TRAIN,dev=DEV,
                runtime=[platform.python_version(),np.__version__,platform.mac_ver()[0]])


def models():
    tok = tokenizer()
    tok.no_truncation()
    return control(False),frozen(),CompactEmbedding(),tok,*bags(tok)


def encode(texts,objects):
    v1,full,small,tok,train,dev = objects
    a = np.stack(list(v1.query_embed(texts,batch_size=64)))
    b,hit,long = [],[],[]
    for s in texts:
        x,seg,*_ = full.encode(s,True)
        b.append(x)
        hit.append(any(i>=N for i in seg))
        long.append(len(set(seg[1:-1]))>32)
    b = np.stack(b)
    c = np.stack(list(small.query_embed(texts,batch_size=64)))
    same = ~np.array(hit)|np.array(long)
    np.testing.assert_array_equal(c[same],b[same])
    q = np.stack([a,b,c])
    for block in q:
        ix.docs.validate(block,len(texts),np.float32,1e-5)
    keys = [tuple(sorted(e.ids)) for e in tok.encode_batch_fast(texts)]
    which = {s:i for i,s in enumerate(dict.fromkeys(texts))}
    return q,dict(group=np.array([which[s] for s in texts]),hit=np.array(hit),long=np.array(long),
                  train=np.array([k in train for k in keys]),dev=np.array([k in dev for k in keys]))


def record_access(name):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    log = json.dumps(dict(ts=now,dataset=name,pid=os.getpid(),argv=["m24/b3_run.py","fresh pinned public B3 inputs"]))
    with (OUT/"access.jsonl").open("a") as f:
        f.write(log+"\n")
    if name in ("scifact","nfcorpus","scidocs","trec-covid","fiqa","arguana"):
        with Path("m7/SIX_ACCESS.log").open("a") as f:
            f.write(log+"\n")


def known(name):
    import b3_inputs
    check(set(b3_inputs.pins())==set(ix.NAMES),"pin roster")
    ids,d,provenance = ix.load(name)
    qids,texts,gold = b3_inputs.load(name,OUT/"public")
    paths = [(OUT/"public"/name/b3_inputs.pins()[name][k]["file"]) for k in ("queries","judgments")]
    return ids,d,qids,texts,gold,provenance,[sha(p) for p in paths]


def run(suite,name,objects,inputs):
    guard()
    start = time.monotonic()
    dest = OUT/suite
    dest.mkdir(exist_ok=True)
    path,npz,ready = [dest/(name+ext) for ext in (".json",".npz",".ready")]
    if path.exists():
        r = read(path)
        check(r["task"]==name and r["inputs"]==inputs and r["paired"]==sha(npz)
              and r["identity"]==read(ready),"resume")
        print(name,"complete receipt checked",flush=True)
        return
    check(not npz.exists(),"partial result requires inspection")
    record_access(name)
    if suite=="known":
        doc_ids,d,qids,texts,gold,provenance,data_hashes = known(name)
    else:
        import b3_embed
        doc_ids,d,qids,texts,gold,provenance,data_hashes = b3_embed.inputs(name)
    check(len(texts)==len(qids)==len(set(qids))>0 and set(qids)==set(gold) and
          all(s.strip() for s in texts) and len(doc_ids)==len(set(doc_ids))==len(d),"coverage")
    available = set(doc_ids)
    check(all(doc in available for g in gold.values() for doc in g),"unmatched judgment")
    del available
    q,extra = encode(texts,objects)
    identity = dict(task=name,index=provenance,files=data_hashes,questions=digest([qids,texts,gold]),
                    q=[hashlib.sha256(m).hexdigest() for m in q],n=len(qids),sources=digest(inputs))
    if ready.exists():
        check(identity==read(ready),"changed inputs")
    else:
        save(ready,identity)
    guard()
    print(name,"ready",len(qids),len(doc_ids),round(time.monotonic()-start,2),flush=True)
    idx,sim = ex.rank(q,d,qids,doc_ids,doc_block=65536,query_block=192)
    y = ex.ndcg(idx,qids,doc_ids,gold)
    report = audit.check(q,d,qids,doc_ids,gold,idx,sim,y)
    guard()
    with npz.open("xb") as f:
        np.savez_compressed(f,idx=idx,score=y,similarity=sim,**extra)
    rec = dict(task=name,inputs=inputs,identity=identity,paired=sha(npz),audit=report,
               no_positive=sum(not any(v>0 for v in g.values()) for g in gold.values()),
               seconds=time.monotonic()-start)
    save(path,rec)
    print(name,"completed and checked",round(rec["seconds"],2),flush=True)


def smoke():
    objects = models()
    q,extra = encode(["What should I do?","coffee maker","rfc1904399","a b c "+" ".join(map(str,range(77)))],objects)
    rng = np.random.default_rng(42)
    d = rng.standard_normal((67,1024),dtype="f")/32
    d[3] = d[4]
    d = d.astype(np.float16)
    ids = [str(i) for i in range(67)]
    qids = ids[:4]
    g = {k:{"23":2,"41":1,k:1} for k in qids}
    g["0"] = {"5":0}
    idx,sim = ex.rank(q,d,qids,ids,doc_block=17,query_block=5)
    audit.check(q,d,qids,ids,g,idx,sim,ex.ndcg(idx,qids,ids,g))
    print("B3 synthetic tie, self-ID, zero positive, all query models and independent scorer passed")


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["smoke"]:
        smoke()
    else:
        suite = sys.argv[1]
        if suite=="known":
            names = ix.NAMES
        elif suite=="external":
            import b3_embed
            names = b3_embed.names()
        else:
            raise ValueError("suite")
        src = sources(suite)
        objects = models()
        for name in names:
            run(suite,name,objects,src)
