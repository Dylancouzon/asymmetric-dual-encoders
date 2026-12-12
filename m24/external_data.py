"""Download only the designated external evaluation splits and encode them offline."""
import json
import sys
import time
import hashlib
import requests
import pyarrow.parquet as pq
import numpy as np
from prepare import ROOT, REV, sha

SETS = {"MLQuestions":("99f13956087b5c2e21beeec8022a5f0f86d9f577","dev"),
        "TempReasonL1":("d74a2efd8a9ea4aca126968b35e8b828caa6f703","test")}


def source(task,download=False):
    rev,split = SETS[task]
    root = ROOT/task
    files,rows = {},{}
    for key in ("queries","corpus","qrels"):
        name = f"{key}/{split}-00000-of-00001.parquet"
        path = root/(key+".parquet")
        if download:
            url = f"https://huggingface.co/datasets/mteb/{task}/resolve/{rev}/{name}"
            response = requests.get(url,timeout=40)
            response.raise_for_status()
            with path.open("xb") as f:
                f.write(response.content)
        files[name] = sha(path)
        rows[key] = pq.read_table(path).to_pylist()
    def unpack(key):
        byid = {r["id"]: ((r.get("title") or "")+" "+r["text"]).strip() for r in rows[key]}
        if len(byid)!=len(rows[key]) or not all(byid.values()):
            raise ValueError("ID or text")
        ids = sorted(byid)
        return ids,[byid[i] for i in ids]
    ids,queries = unpack("queries")
    docs,texts = unpack("corpus")
    idx = {s:i for i,s in enumerate(docs)}
    gold = {k:[] for k in ids}
    for row in rows["qrels"]:
        if row["score"]!=1:
            raise ValueError("nonbinary relevance")
        gold[row["query-id"]].append(idx[row["corpus-id"]])
    if not all(g and len(set(g))==len(g) for g in gold.values()):
        raise ValueError("missing or repeated labels")
    return queries,texts,ids,[gold[i] for i in ids],files


def run(task):
    root = ROOT/task
    root.mkdir(exist_ok=False,parents=True)
    queries,texts,ids,gold,files = source(task,True)
    print(task,len(queries),len(texts),len(set(texts)),len(set(queries)),flush=True)
    import torch
    import teacher as t
    if t.TEACHER_REV != REV or t.DOC_PREFIX:
        raise ValueError("teacher")
    rec = dict(files=files,rev=SETS[task][0],split=SETS[task][1],prefix=t.QUERY_PREFIX,
               teacher=REV,teacher_script=sha("m7src/teacher.py"),torch=torch.__version__,
               script=sha(__file__),precision="fp16 MPS with float32 output")
    for key,inputs,pre in [("docs",texts,""),("queries",queries,t.QUERY_PREFIX)]:
        blocks = []
        start = time.monotonic()
        for lo in range(0,len(inputs),1024):
            blocks.append(t.encode(inputs[lo:lo+1024],prefix=pre,dtype=torch.float16,batch_tokens=4096))
            print(task,key,lo,round(time.monotonic()-start,2),flush=True)
        b = np.vstack(blocks)
        if b.shape!=(len(inputs),1024) or not np.allclose(np.linalg.norm(b,axis=1),1,atol=1e-5):
            raise ValueError("invalid shape or norm")
        path = root/(key+".npy")
        np.save(path,b)
        rec[key] = dict(order=t.sha_texts(inputs),digest=sha(path))
    (root/"meta.json").write_text(json.dumps(rec,indent=2))


if __name__=="__main__":
    for arg in sys.argv[1:]:
        run(arg)
