"""Development only. Check the two input matrices and reproduce the baseline first."""
import os
import sys
import hashlib
import math
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pytrec_eval

from nano import BASE,ROOT,STELLA,read,save,sha,digest,model,session,raw,norm,package
sys.path.insert(0,"m24")
import prepare

TASKS = ("squad","esci")


def independent(task):
    # Reconstruct IDs and labels independently of the row-index loader.
    queries, docs, positive, seen = {}, {}, {}, {}
    if task == "squad":
        file = prepare.SQUAD/"validation-00000-of-00001.parquet"
        for row in pq.read_table(file,columns=["id","question","context"]).to_pylist():
            q = row["id"]
            assert q not in queries
            queries[q] = row["question"]
            d = hashlib.sha256(row["context"].encode()).hexdigest()
            assert docs.setdefault(d,row["context"]) == row["context"]
            positive[q] = {d}
    else:
        files = sorted(prepare.ESCI.glob("test-*.parquet"))
        cols = ["query_id","query","product_id","product_title","esci_label"]
        tables = [pq.read_table(f,columns=cols,filters=[("product_locale","=","us")]) for f in files]
        ids = {str(i) for t in tables for i in t["query_id"].to_pylist()}
        keep = set(sorted(ids,key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:1024])
        for table in tables:
            for batch in table.to_batches(8192):
                for r in batch.to_pylist():
                    q = str(r["query_id"])
                    if q not in keep:
                        continue
                    assert queries.setdefault(q,r["query"]) == r["query"]
                    d, title, label = r["product_id"],r["product_title"],r["esci_label"]
                    assert label in ("Exact","Substitute","Complement","Irrelevant")
                    assert seen.setdefault((q,d),label) == label
                    if not (title or "").strip():
                        continue
                    docs[d] = min(title,docs.get(d,title))
                    if label == "Exact":
                        positive.setdefault(q,set()).add(d)
    ids = sorted(docs)
    assert not set(ids).intersection(queries)
    assert len(queries) == len(positive)
    return ids,docs,queries,positive


def data(task,offset=0):
    assert task in TASKS
    prepare.ROOT = Path(os.environ["M24_INPUT"])
    source = read("m24/u1_source.json")
    assert sha("m24/prepare.py")==source["scripts"]["prepare.py"]
    rec = source["tasks"][task]["inputs"]
    assert read(prepare.ROOT/task/"meta.json")==rec and rec["revision"]==STELLA
    assert rec["dtype"]=="fp16 MPS, fp32 output" and rec["teacher"]==sha("m7src/teacher.py")
    assert rec["script"] in (source["scripts"]["prepare.py"],"08819de1c1b4e9786e3ff377f084438bbc89c9fd8dfe644c88a02ecd5805e332")
    texts,queries,qids,gold,note = prepare.dataset(task)
    assert all(rec[k]==v for k,v in note.items())
    d,_ = prepare.get_vectors(task)
    assert d.dtype==np.float32 and len(d)==len(texts)
    assert hashlib.sha256(b"".join(s.encode()+b"\0" for s in texts)).hexdigest()==rec["doc_order"]
    ids,docs,qs,rel = independent(task)
    assert texts==[docs[k] for k in ids] and qids==sorted(qs) and queries==[qs[k] for k in qids]
    assert all({ids[j] for j in g}==rel[q] for q,g in zip(qids,gold,strict=True))
    assert sha("m24/u1_source.npz")==source["paired_sha256"]
    with np.load("m24/u1_source.npz") as z:
        assert qids==z[task+"_qids"].tolist()
        assert [min(len(g),10) for g in gold]==z[task+"_ideal_count"].tolist()
    order = sorted(range(len(qids)), key=lambda i:hashlib.sha256(qids[i].encode()).digest())[offset:offset+1024]
    assert len(order)==1024
    select = lambda a:[a[i] for i in order]
    meta = dict(inputs=rec, ordered_doc_ids=digest(ids),ordered_query_ids=digest(select(qids)),
                formatted_queries=digest(select(queries)),judgments=digest(select(gold)),offset=offset,
                missing=0,self_matches=0,duplicate_queries=len(order)-len(set(select(queries))),
                duplicate_documents=len(texts)-len(set(texts)),scored=len(order))
    return d.astype(float),select(queries),select(gold),meta


def score(q,d,gold):
    assert len(q)==len(gold) and q.shape[1]==d.shape[1]==1024
    np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-5)
    top = []
    ties = 0
    for i in range(0,len(q),64):
        v = q[i:i+64].astype(float)
        dots = v@d.T
        alt = np.einsum("ij,kj->ik",v,d,optimize=False)
        assert np.max(np.abs(dots-alt))<1e-10
        for a,b,x in zip(dots,alt,v,strict=True):
            boundary = -np.partition(-a,9)[9]
            ix = np.flatnonzero(a>=boundary-1e-10)
            if len(ix)>10 or np.min(np.diff(np.sort(a[ix])))<=1e-10:
                for j in ix:
                    a[j] = b[j] = math.fsum(x*d[j])
            rank = np.argsort(-a,kind="stable")[:10]
            ref = ix[np.lexsort((ix,-b[ix]))[:10]]
            assert np.array_equal(rank,ref)
            ties += int(len(np.unique(a[ix])) < len(ix))
            top.append(rank.tolist())
    weights = 1/np.log2(np.arange(2,12))
    y = np.array([sum(weights[j] for j,k in enumerate(row) if k in g)/weights[:len(g)].sum()
                  for row,g in zip(top,gold,strict=True)])
    labels = {str(i):{str(k):1 for k in g} for i,g in enumerate(gold)}
    runs = {str(i):{str(k):float(10-j) for j,k in enumerate(r)} for i,r in enumerate(top)}
    ref = pytrec_eval.RelevanceEvaluator(labels,{"ndcg_cut.10"}).evaluate(runs)
    np.testing.assert_allclose(y,[ref[str(i)]["ndcg_cut_10"] for i in range(len(y))],atol=1e-12,rtol=0)
    return y,dict(ndcg=float(y.mean()),tied_queries=ties,ranking=digest(top))


def baseline(task, offset=0):
    assert read(ROOT/"baseline.json")["files"]==package()
    d,texts,gold,meta = data(task,offset)
    m,s = model(),session()
    x = np.stack(list(m.query_embed(texts,batch_size=32)))
    y,rec = score(x,d,gold)
    tok = m.model.tokenizer
    tok.no_padding()
    rows = [tok.encode(t).ids for t in texts]
    sums,ends = map(np.vstack,zip(*(raw(s,rows[i:i+32]) for i in range(0,len(rows),32))))
    check,other = score(norm(sums),d,gold)
    np.testing.assert_allclose(x,norm(sums),atol=1e-5)
    np.testing.assert_allclose(y,check,atol=1e-12)
    path = ROOT/f"{task}{offset}.npz"
    with path.open("xb") as f:
        np.savez(f,x=x,sums=sums,ends=ends,y=y)
    rec.update(inputs=meta,reference=other,raw=sha(path),baseline=sha(ROOT/"baseline.json"),
               source=sha(__file__),length_percentiles=np.percentile(list(map(len,rows)),[0,50,95,100]).tolist())
    save(path.with_suffix(".json"),rec)
    print(task,offset,rec["ndcg"],rec["tied_queries"],other,flush=True)


if __name__=="__main__":
    for name in TASKS:
        baseline(name)
