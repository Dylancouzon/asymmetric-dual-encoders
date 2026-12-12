"""Exposed development. Compare only frozen seed 25 with Nano."""
import hashlib
import re
import time
import numpy as np
import pyarrow.parquet as pq
from disjoint import HERE,cohort,TOK,TASKS,prepare
from nano import ROOT,BASE,read,sha,digest,save,STELLA,package,model,norm,raw,session
from development import score
from screen import bootstrap,estimate
from backbone import guard


def check_rows(task,p):
    ids,ds=p["ids"],p["doc_ids"]
    assert len(set(ids))==len(ids)==1024 and sorted(set(ds))==ds and not set(ds)&set(ids)
    query=dict(zip(ids,p["texts"],strict=True))
    documents={}
    relevant={q:set() for q in ids}
    if task=="squad":
        path=prepare.SQUAD/"validation-00000-of-00001.parquet"
        for r in pq.read_table(path,columns=["context","question","id"]).to_pylist():
            x=r["context"]
            d=hashlib.sha256(x.encode()).hexdigest()
            documents[d]=x
            if r["id"] in query:
                assert r["question"]==query[r["id"]]
                relevant[r["id"]].add(d)
    else:
        for path in sorted(prepare.ESCI.glob("test-*.parquet")):
            table=pq.read_table(path,filters=[("query_id","in",[int(q) for q in ids]),("product_locale","=","us")],
                                columns=["product_id","product_title","query","query_id","esci_label"])
            for row in table.to_pylist():
                q=str(row["query_id"])
                assert row["query"]==query[q]
                title=row["product_title"]
                if title and title.strip():
                    d=row["product_id"]
                    documents[d]=min(documents.get(d,title),title)
                    if row["esci_label"]=="Exact":
                        relevant[q].add(d)
    assert sorted(documents)==ds and [documents[d] for d in ds]==p["docs"]
    for q,g in zip(ids,p["gold"],strict=True):
        assert g and len(set(g))==len(g) and relevant[q]=={ds[j] for j in g}


def vectors(task,p):
    if task=="squad":
        x,rec=prepare.get_vectors(task)
        assert rec==read("m25/repeat_cohort.json")[task]["initial"]["inputs"]
    else:
        rec=read(HERE/"done.json")
        job=rec["job"]
        assert job==read(HERE/"job.json") and rec["smoke"]["job"]==sha(HERE/"job.json")
        assert job["source"]==sha("m25/repeat_docs.py") and job["rev"]==STELLA and job["inputs"]==sha(HERE/"esci.json")
        assert job["order"]==hashlib.sha256(b"".join(t.encode()+b"\0" for t in p["docs"])).hexdigest()
        parts=[]
        for i in range(0,len(p["docs"]),512):
            path=HERE/f"title-{i}.npy"
            order=hashlib.sha256(b"".join(t.encode()+b"\0" for t in p["docs"][i:i+512])).hexdigest()
            assert sha(path)==rec["parts"][str(i)]
            assert read(path.with_suffix(".json"))==[sha(HERE/"job.json"),i,order,sha(path)]
            parts.append(np.load(path))
        x=np.vstack(parts)
    assert x.shape==(len(p["doc_ids"]),1024) and x.dtype==np.float32
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=1e-5)
    return x.astype(float)


def main():
    start=time.monotonic()
    rng=np.random.default_rng(251212)
    assert package()==read("m25/baseline.json")["files"]
    assert {p.name:sha(p) for p in (ROOT/"M6").iterdir()}==read("m25/m6_export.json")["files"]
    r=dict(source=sha(__file__),scorer=sha("m25/development.py"),sampler=sha("m25/screen.py"),
           docs=sha(HERE/"done.json"),cohort=sha("m25/repeat_cohort.json"),
           baseline=sha("m25/baseline.json"),candidate=sha("m25/m6_export.json"),seed=251212,draws=10000,tasks={})
    draws=[]
    records={}
    for task,p,note in cohort():
        assert dict(**note,private=sha(HERE/f"{task}.json"))==read("m25/repeat_cohort.json")[task]
        assert p==read(HERE/f"{task}.json")
        check_rows(task,p)
        docs=vectors(task,p)
        texts=p["texts"]
        gold=p["gold"]
        enc=model()
        q=np.stack(list(enc.query_embed(texts,batch_size=32)))
        ref=session()
        rows=[x.ids for x in TOK.encode_batch(texts)]
        independent=norm(np.vstack([raw(ref,rows[i:i+32])[0] for i in range(0,len(rows),32)]))
        np.testing.assert_allclose(q,independent,atol=1e-5,rtol=0)
        y,base=score(q,docs,gold)
        y2,control=score(independent,docs,gold)
        np.testing.assert_allclose(y,y2,atol=1e-12,rtol=0)
        print(task,base["ndcg"],control==base,guard(start),flush=True)
        v=np.stack(list(model(ROOT/"M6").query_embed(texts,batch_size=32)))
        assert q.dtype==v.dtype==np.float32
        z,candidate=score(v,docs,gold)
        delta=z-y
        group=[g[0] for g in gold] if task=="squad" else np.arange(len(gold))
        count,b=bootstrap(group,delta[:,None],rng)
        draws.append(b[:,0])
        a=dict(base=base,control=control,candidate=candidate,groups=count,delta=estimate(delta.mean(),b[:,0]),
               better=int((delta>0).sum()),worse=int((delta<0).sum()),equal=int((delta==0).sum()))
        if task=="esci":
            messy=np.array([bool(re.search(r"[\d]|[^\w\s]",x)) for x in texts])
            a["punctuation_or_digits"]=dict(n=int(messy.sum()),delta=float(delta[messy].mean()))
        r["tasks"][task]=a
        print(task,a["delta"],guard(start),flush=True)
        records[task]=np.stack([y,z])
    points=[r["tasks"][t]["delta"][0] for t in TASKS]
    r["macro"]=estimate(np.mean(points),np.mean(draws,axis=0))
    r["repeat"]=bool(min(points)>=0 and r["macro"][0]>=.003)
    r["target"]=bool(r["repeat"] and min(points)>0 and r["macro"][0]>=.010 and r["macro"][1]>0)
    pair=HERE/"scores.npz"
    with pair.open("xb") as f:
        np.savez(f,**records)
    r["paired"]=sha(pair)
    print(r["macro"],r["repeat"],r["target"])
    save(HERE/"report.json",r)


if __name__=="__main__":
    main()
