"""G13. Pinned BRIGHT development subset. No model selection from held-out benchmarks."""
from pathlib import Path
import hashlib
import json
import subprocess
import time
import sys
from datetime import datetime,timezone
import numpy as np
import pyarrow.parquet as pq
import prepare
from public_words import sha,save,read,STELLA

OUT = Path("work/m24/long_docs_replay")
REV = "8c3fa985016abc6b0e914d82dd01950e0669c0b7"
PINS = {
    "economics": ("f3ba8a0fbc9a9aed07b4970cc686e32cfefcd06d6922402587adf871f006394c",
                  "2a79f0f3a881c7c03a258cf8ef8ac2db1ca9080963252d9a020bb45a264aa037"),
    "psychology": ("085d381739cb24b4227dfaf577f39d0adcad8b7b1ae74be028ac239d37be3c1d",
                   "404e7dff2a4528419df0bdc162541e92138e35b78918d82d3a04ade5b8f7876b")
}


def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False).encode()).hexdigest()


def data(task,fetch=False):
    paths = []
    for group,expected in zip(("documents","examples"),PINS[task],strict=True):
        name = task+"-00000-of-00001.parquet"
        path = OUT/(group+"_"+name)
        if fetch and not path.exists():
            url = f"https://huggingface.co/datasets/xlangai/BRIGHT/resolve/{REV}/{group}/{name}"
            subprocess.run(["curl","-fsSL","--retry","2","--max-time","60",url,"-o",str(path)],check=True)
        if sha(path)!=expected:
            raise ValueError("source")
        paths.append(path)
    raw = pq.read_table(paths[0],columns=["id","content"]).to_pylist()
    questions = pq.read_table(paths[1],columns=["id","query","gold_ids","excluded_ids"]).to_pylist()
    docs = {r["id"]:r["content"] for r in raw}
    if len(docs)!=len(raw) or len({q["id"] for q in questions})!=len(questions):
        raise ValueError("duplicate ID")
    if any(not q["query"] or q["excluded_ids"] not in ([],["N/A"]) or not q["gold_ids"] for q in questions):
        raise ValueError("unsupported labels")
    if "N/A" in docs:
        raise ValueError("ambiguous sentinel")
    pos = {k for q in questions for k in q["gold_ids"]}
    if not pos.issubset(docs) or len(pos)>2048 or len(docs)<2048:
        raise ValueError("coverage")
    sample = sorted(docs.keys()-pos,key=lambda k:(hashlib.sha256(k.encode()).digest(),k))[:2048-len(pos)]
    ids = sorted(pos.union(sample))
    index = {k:i for i,k in enumerate(ids)}
    texts = [docs[k] for k in ids]
    if not all(x and x.strip() for x in texts):
        raise ValueError("empty document")
    gold = [sorted({index[d] for d in q["gold_ids"]}) for q in questions]
    rec = dict(source=sha(__file__),rev=REV,hashes=list(PINS[task]),documents=len(docs),retained=len(ids),
               positives=len(pos),queries=len(gold),order=digest([ids,texts]),labels=digest(questions))
    return rec,texts,[q["query"] for q in questions],gold


def worker(deadline):
    import teacher as t
    import torch
    if (STELLA!=t.TEACHER_REV or t.DEVICE!="mps" or t.DOC_PREFIX or t.SPEC.pooling!="mean" or
        t.SPEC.post_dense!="2_Dense_1024"):
        raise ValueError("document encoder")
    start = time.monotonic()
    until = datetime.strptime(deadline,"%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    def check_time():
        if time.monotonic()-start>=290 or datetime.now(timezone.utc)>=until:
            raise TimeoutError("local GPU window")
    def run(texts):
        check_time()
        x = t.encode(texts,prefix="",batch_tokens=4096,dtype=torch.float16)
        check_time()
        m = torch.mps.driver_allocated_memory()
        print(task,len(x),round(time.monotonic()-start,2),m,flush=True)
        if (m>11*2**30 or x.dtype!=np.float32 or x.shape!=(len(texts),1024) or
            not np.allclose(np.linalg.norm(x,axis=1),1.,atol=1.e-5)):
            raise ValueError("vectors")
        return x
    for task in PINS:
        rec,texts,*_ = data(task)
        manifest = OUT/(task+".json")
        model = dict(data=rec,teacher=sha("m7src/teacher.py"),revision=STELLA,torch=torch.__version__,dtype="fp16 MPS, float32 output")
        if manifest.exists():
            _,prior = matrix(task,rec)
            if any(prior[k]!=v for k,v in model.items()):
                raise ValueError("different completed model")
            print(task,"verified existing",sha(manifest),flush=True)
            continue
        small = run(texts[:16])
        large = run(texts[:64])
        parts = []
        def block(i):
            p = OUT/f"{task}_{i}.npy"
            if not p.exists():
                x = run(texts[i:i+128])
                with p.open("xb") as f:
                    np.save(f,x)
                save(p.with_suffix(".json"),dict(model=model,index=i,sha=sha(p)))
            if read(p.with_suffix(".json"))!=dict(model=model,index=i,sha=sha(p)):
                raise ValueError("checkpoint")
            return sha(p)
        first = block(0)
        for i in range(0,len(texts),128):
            parts.append(block(i))
        x = np.load(OUT/f"{task}_0.npy")
        agreement = min(float(np.min((a*x[:len(a)]).sum(1))) for a in (small,large))
        if agreement<.999 or first!=parts[0]:
            raise ValueError("alignment")
        check_time()
        save(manifest,dict(**model,parts=parts,agreement=agreement))
        print(task,"complete",sha(manifest),flush=True)


def matrix(task,meta):
    rec = read(OUT/(task+".json"))
    if (rec["data"]!=meta or rec["teacher"]!=sha("m7src/teacher.py") or rec["revision"]!=STELLA
        or rec["agreement"]<.999 or len(rec["parts"])!=16):
        raise ValueError("model")
    blocks = []
    for j,expected in enumerate(rec["parts"]):
        p = OUT/f"{task}_{j*128}.npy"
        if sha(p)!=expected:
            raise ValueError("digest")
        blocks.append(np.load(p))
    d = np.vstack(blocks)
    if d.shape!=(2048,1024) or not np.allclose(np.linalg.norm(d,axis=1),1.,atol=1.e-5):
        raise ValueError("documents")
    return d,rec


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        OUT.mkdir(mode=0o700,exist_ok=True)
        for task in PINS:
            print(task,data(task,True)[0],flush=True)
    elif sys.argv[1]=="worker":
        worker(sys.argv[2])
    else:
        raise ValueError("command")
