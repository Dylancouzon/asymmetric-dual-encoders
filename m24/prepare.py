"""Prepare exploratory U1 documents or isolated token vectors, offline on the Mac."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq

os.environ.update(HF_HUB_OFFLINE="1", M7_DEVICE="mps", M7_ENCODER="stella-400M-v5")
sys.path.insert(0, "m7src")
ROOT = Path("work/m24")
HUB = Path.home() / ".cache/huggingface/hub"
REV = "ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20"
SQUAD = HUB / "datasets--rajpurkar--squad/snapshots/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text"
ESCI = HUB / "datasets--tasksource--esci/snapshots/8113b17a5d4099e20243282c926f1bc1a08a4d13/data"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dataset(name):
    products, texts, gold = {}, {}, {}
    missing = 0
    if name == "squad":
        files = [SQUAD / "validation-00000-of-00001.parquet"]
        for r in pq.read_table(files[0], columns=["context","id","question"]).to_pylist():
            q = r["id"]
            if q in texts:
                raise ValueError("duplicate question id")
            texts[q] = r["question"]
            doc = hashlib.sha256(r["context"].encode()).hexdigest()
            products[doc] = r["context"]
            gold[q] = {doc}
    elif name == "esci":
        files = sorted(ESCI.glob("test-*.parquet"))
        if len(files) != 4:
            raise ValueError("missing test shard")
        import pyarrow as pa
        import pyarrow.compute as pc
        cols = ["query_id", "query", "product_id", "product_title", "esci_label"]
        data = pa.concat_tables([pq.read_table(p, filters=[("product_locale","=","us")],
                                               columns=cols) for p in files])
        selected = sorted(data["query_id"].unique().to_pylist(),
                          key=lambda x: hashlib.sha256(str(x).encode()).digest())[:1024]
        rows = data.filter(pc.is_in(data["query_id"], value_set=pa.array(selected)))
        for r in rows.to_pylist():
            q, doc = str(r["query_id"]), r["product_id"]
            if texts.setdefault(q,r["query"]) != r["query"]:
                raise ValueError("inconsistent query")
            if not (r["product_title"] or "").strip():
                missing += 1
                continue
            title = r["product_title"]
            products[doc] = min(products.get(doc,title),title)
            if r["esci_label"] == "Exact":
                gold.setdefault(q,set()).add(doc)
        if len(texts) != 1024:
            raise ValueError("query count")
    else:
        raise ValueError(name)
    sources = {str(p.relative_to(HUB)):sha(p) for p in files}
    if any(sha_id != (HUB / p).resolve().name for p,sha_id in sources.items()):
        raise ValueError("source blob hash")
    docs = sorted(products)
    index = {d:i for i,d in enumerate(docs)}
    ids = sorted(gold)
    note = dict(sources=sources, n_docs=len(docs), n_queries=len(ids),
                missing_title_rows=missing, no_positive=len(texts)-len(ids))
    return [products[d] for d in docs], [texts[i] for i in ids], ids, [
        sorted(index[d] for d in gold[q]) for q in ids], note


def get_vectors(name):
    path = ROOT / name
    rec = json.loads((path / "meta.json").read_text())
    p = path / "vectors.npy"
    if rec["sha256"] != sha(p) or rec["revision"] != REV:
        raise ValueError("vector mismatch")
    x = np.load(p)
    if x.shape != (rec["n_docs"],1024) or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5):
        raise ValueError("bad vectors")
    return x,rec


def make(name):
    import teacher as t
    import torch
    if t.TEACHER_REV != REV or t.DOC_PREFIX or t.SPEC.post_dense != "2_Dense_1024":
        raise ValueError("wrong encoder")
    start = time.monotonic()
    path = ROOT / name
    path.mkdir(parents=True, exist_ok=False)
    if name in ("lex_doc","lex_query"):
        tok,model = t.load_teacher(dtype=torch.float16)
        dense = t.load_post_dense(t.SPEC)
        prefix = t.QUERY_PREFIX if name == "lex_query" else ""
        pre = tok(prefix,add_special_tokens=False)["input_ids"]
        note = dict(n_docs=tok.vocab_size,prefix=prefix)
        if tok.vocab_size != 30522:
            raise ValueError("unexpected vocab")
        def batches():
            for i in range(0,30522,256):
                batch = [[tok.cls_token_id,*pre,v,tok.sep_token_id] for v in range(i,min(i+256,30522))]
                ids = torch.tensor(batch,device="mps")
                mask = torch.ones_like(ids)
                h = model(input_ids=ids,attention_mask=mask).last_hidden_state
                yield t.pool_project_normalize(h,mask,"mean",dense).cpu().numpy()
    else:
        docs,_,_,_,note = dataset(name)
        note.update(doc_order=t.sha_texts(docs))
        def batches():
            for i in range(0,len(docs),512):
                yield t.encode(docs[i:i+512],dtype=torch.float16,batch_tokens=4096)
    print(name, note["n_docs"], flush=True)
    blocks = []
    with torch.no_grad():
        for i,b in enumerate(batches()):
            if not np.isfinite(b).all():
                raise ValueError("nonfinite")
            blocks.append(b)
            if i%8 == 0:
                print(name,len(b),i,round(time.monotonic()-start,2),flush=True)
    vec = np.vstack(blocks)
    np.save(path/"vectors.npy",vec)
    note.update(revision=REV, sha256=sha(path/"vectors.npy"), dtype="fp16 MPS, fp32 output",
                script=sha(__file__), teacher=sha("m7src/teacher.py"), torch=torch.__version__)
    (path/"meta.json").write_text(json.dumps(note,indent=2))
    get_vectors(name)
    print(name, "complete",note,flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        make(arg)
