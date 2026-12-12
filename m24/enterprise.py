"""T2. Separate synthetic enterprise stress test. No adjustment to T1."""
from collections import Counter
from pathlib import Path
import sys
import tempfile
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import transfer as t
from public_words import sha,save,read
from enterprise_index import DATA,DOC,DOCUMENTS,doc_ids,batches,inputs,digest,top,write,seal

REV = "69916e31c68aa5963c00248fd7f0bc12d04fd235"
Q = DATA/"questions.parquet"
QUESTIONS = "e25066f4eff3843dd0f3df0d1348113471e072e75007ffe390a0aa83f2a80af2"
FILE = Path("m24/t2.json")
SCRIPTS = ("enterprise.py","enterprise_index.py","ENTERPRISE.md",*t.SCRIPTS.split())


def groups(gold):
    # Connected components across all positive document links.
    parent = list(range(len(gold)))
    def root(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners = {}
    for i,g in enumerate(gold):
        for j in g:
            first = owners.setdefault(j,i)
            parent[root(i)] = root(first)
    return np.unique([root(i) for i in range(len(gold))],return_inverse=True)[1]


def align(rows,index):
    ids,questions,gold,skip,all_ids = [],[],[],Counter(),set()
    for r in sorted(rows,key=lambda row:row["question_id"]):
        k,links = r["question_id"],r["expected_doc_ids"]
        if not isinstance(k,str) or not k or k in all_ids or (links is not None and not isinstance(links,list)):
            raise ValueError("question metadata")
        all_ids.add(k)
        if not links:
            skip[str(r["question_type"])]+=1
            continue
        s = r["question"]
        if not isinstance(s,str) or not s.strip() or any(j not in index for j in links):
            raise ValueError("unaligned question")
        ids.append(k)
        questions.append(s)
        gold.append({index[d]:1 for d in sorted(set(links))})
    if not ids:
        raise ValueError("no positives")
    return ids,questions,gold,dict(skip)


def prepare(bounds=False):
    if sha(Q)!=QUESTIONS:
        raise ValueError("questions")
    raw = doc_ids(DOC,bounds)
    index = {k:i for i,k in enumerate(sorted(raw))}
    fields = ["question_id","question_type","question","expected_doc_ids"]
    rows = pq.read_table(Q,columns=fields,use_threads=False).to_pylist()
    if len(rows)!=500:
        raise ValueError("question count")
    ids,texts,gold,skips = align(rows,index)
    if bounds:
        linked = [(i,index[k],digest(k)) for k,n in Counter(raw).items() if n>1
                  for i,g in enumerate(gold) if index[k] in g]
        if len(linked)!=1 or linked[0][-1]!="b88e276244899b273a2c855e7b77d6ec74303db8772fa526bd2f80c9f726b0a4":
            raise ValueError("ambiguous link accounting")
    tok,encode = t.encoders()
    train,dev = t.bags(tok)
    terms = [e.ids for e in tok.encode_batch_fast(texts)]
    bags = [tuple(sorted(z)) for z in terms]
    matches = np.asarray([[k in train,k in dev] for k in bags])
    a,n = encode(texts)
    spec = dict(revision=REV,questions=QUESTIONS,documents=DOCUMENTS,lock=t.LOCK,train=t.TRAIN,dev=t.DEV,
        scripts={k:sha("m24/"+k) for k in SCRIPTS},ids=digest(ids),texts=digest(texts),grades=digest(gold),
        ordered_docs=digest(sorted(raw)),input=inputs(raw),n=len(ids),skipped=skips,
        duplicate_questions=len(texts)-len(set(texts)),fallback=int(((n==0)|(n>32)).sum()),
        truncated=sum(len(z)>512 for z in terms))
    if bounds:
        i,last,_ = linked[0]
        spec.update(affected=i,first=last-1,second=last)
        spec["scripts"].update({k:sha("m24/"+k) for k in ("enterprise_bounds.py","BOUNDS.md")})
    return spec,np.stack(a),gold,matches


def query(bounds=False):
    spec,v,_,_ = prepare(bounds)
    path = DATA/"vectors.npy"
    if path.exists():
        np.testing.assert_array_equal(v,np.load(path))
    else:
        write(path,v)
    stamp = DATA/"job.json"
    spec.update(vectors=sha(path))
    if not stamp.exists():
        save(stamp,spec)
    if read(stamp)!=spec:
        raise ValueError("changed inputs")
    print(spec["n"],spec["skipped"],spec["vectors"])


def summary(a):
    w = a["ideal"]
    scores = np.column_stack([t.ndcg(a[k],w) for k in t.MODELS_USED])
    g = a["group"]
    draws = t.sample(scores[:,1]-scores[:,0],g,np.random.default_rng(20261213))
    overlap = a["overlap"]
    keep = ~overlap.any(1)
    return dict(**t.delta_stats(scores),interval=np.percentile(draws,[2.5,97.5]).tolist(),groups=len(set(g)),
                max_group=int(np.bincount(g).max()),train_dev_overlap=overlap.sum(0).tolist(),
                disjoint=t.delta_stats(scores[keep]) if keep.any() else None)


def completed(bounds=False):
    spec,v,gold,overlap = prepare(bounds)
    spec["vectors"] = sha(DATA/"vectors.npy")
    np.testing.assert_array_equal(v,np.load(DATA/"vectors.npy"))
    if spec!=read(DATA/"job.json"):
        raise ValueError("query inputs")
    index = read(DATA/"index.json")
    r = read(DATA/"ranking.json")
    if (r["spec"]!=index["spec"] or index["spec"]!=spec["input"] or r["queries"]!=spec["vectors"]
        or r["sha"]!=sha(DATA/"top.npy") or r["index"]!=sha(DATA/"index.json")
        or r["ids"]!=spec["ordered_docs"] or not index["agreement"]>.999):
        raise ValueError("provenance")
    ranks = np.load(DATA/"top.npy")
    if (ranks.shape!=(2,len(gold),10) or ranks.dtype!=np.int32 or np.min(ranks)<0 or
        ranks.max()>=spec["input"]["n"] or np.any(np.diff(np.sort(ranks,axis=2),axis=2)==0)):
        raise ValueError("rank coverage")
    return spec,gold,overlap,ranks,index,r


def finish():
    if FILE.exists() or FILE.with_suffix(".npz").exists():
        raise FileExistsError(FILE)
    spec,gold,overlap,ranks,index,r = completed()
    a = dict(group=groups(gold),overlap=overlap,top=ranks)
    for k,row in zip(t.MODELS_USED,ranks,strict=True):
        a[k],a["ideal"] = t.values(row,gold)
        np.testing.assert_allclose(t.ndcg(a[k],a["ideal"]),t.independent(row,gold),atol=1.e-12,rtol=0)
    with FILE.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,**a)
    save(FILE,dict(job=spec,worker={k:v for k,v in index.items() if k!="shards"},ranking=r,
                   paired=sha(FILE.with_suffix(".npz")),results=summary(a),seed=20261213,draws=t.DRAWS))
    verify()


def verify():
    r = read(FILE)
    p = FILE.with_suffix(".npz")
    if (r["paired"]!=sha(p) or r["job"]["lock"]!=t.LOCK or r["seed"]!=20261213 or r["draws"]!=t.DRAWS):
        raise ValueError("receipt")
    with np.load(p) as f:
        if summary(f)!=r["results"]:
            raise ValueError("score replay")
    print("T2 verified",r["results"])


def check():
    ids = [str(i) for i in reversed(range(521))]
    with tempfile.TemporaryDirectory() as d:
        receipt = Path(d)/"test.json"
        seal(receipt,dict(shards=["a"]),1)
        h = sha(receipt)
        seal(receipt,dict(shards=["a"]),2)
        assert sha(receipt)==h
        try:
            seal(receipt,dict(shards=["b"]),2)
        except ValueError:
            assert sha(receipt)==h
        else:
            raise AssertionError("changed index")
        p = Path(d)/"p"
        pq.write_table(pa.table(dict(doc_id=ids,title=[None,"  t  "]+["t"]*519,content=["x",None]+[" x  "]*519)),
                       p,row_group_size=55)
        result = list(batches(p,ids))
        assert result[0][1][:3]==["x","t","t x"] and len(result[1][1])==9
    index = {k:i for i,k in enumerate(sorted(ids))}
    rows = [dict(question_id=str(i),question="?",question_type="example",expected_doc_ids=g)
            for i,g in enumerate((["0","5"],["1"],["1","5"],None,["2"]))]
    _,_,gold,skip = align(rows,index)
    assert skip=={"example":1} and groups(gold).tolist()==[0,0,0,1]
    docs = np.eye(521,1024,dtype="f")
    order = np.argsort(ids)
    dest = np.argsort(order)
    sorted_docs = np.empty_like(docs)
    sorted_docs[dest] = docs
    np.testing.assert_array_equal(sorted_docs,docs[order])
    q = docs[:34]
    np.testing.assert_array_equal(top(q,sorted_docs.astype("d")),t.ranks(q,docs[order]))
    print("T2 fixtures passed")


if __name__=="__main__":
    {"query":query,"finish":finish,"verify":verify,"check":check}[sys.argv[1]]()
