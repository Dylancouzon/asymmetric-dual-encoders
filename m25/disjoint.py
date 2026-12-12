"""Prepare only the second development block. No candidate scores."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pyarrow.parquet as pq
from learn import TOK, OUT, data, TASKS
from nano import ROOT, read, save, sha, digest, fit_inputs
from development import prepare

HERE=OUT/"repeat"


def order(q):
    return hashlib.sha256(q.encode()).digest()


def bags(texts):
    return [tuple(sorted(v.ids)) for v in TOK.encode_batch(texts)]


def shopping():
    prior=Path(os.environ["M24_INPUT"])/"shop_edits"
    job=read(prior/"input.json")
    assert sha(prior/"done.json")=="f7f18db24177c0d3a30387076d8ed021944774b949267f7e1ffdd27796035177"
    assert read(prior/"done.json")["input"]==sha(prior/"input.json")
    titles=read(prior/"texts.json")
    assert hashlib.sha256(json.dumps(titles,ensure_ascii=False).encode()).hexdigest()==job["texts"]
    assert len(titles)==job["products"] and job["selected"]==512
    exclusions=set(titles)
    paths=sorted(prepare.ESCI.glob("test-*.parquet"))
    assert {str(p.relative_to(prepare.HUB)):sha(p) for p in paths}==job["files"]==read("m24/u1_source.json")["tasks"]["esci"]["inputs"]["sources"]
    cols=["query_id","query","product_id","product_title","esci_label"]
    rows=defaultdict(list)
    qs={}
    by_product=defaultdict(set)
    for p in paths:
        for batch in pq.read_table(p,columns=cols,filters=[("product_locale","=","us")]).to_batches(8192):
            for q,x,d,title,y in zip(*(v.to_pylist() for v in batch.columns),strict=True):
                q=str(q)
                assert qs.setdefault(q,x)==x and y in ("Exact","Substitute","Complement","Irrelevant")
                if (title or "").strip():
                    rows[q].append((d,title,y))
                    by_product[d].add(title)
    # A unique title outside G11 would necessarily appear there if this ID had been selected.
    safe={d for d,v in by_product.items() if len(v)==1 and v.isdisjoint(exclusions)}
    allowed={q for q,r in rows.items() if any(d in safe for d,_,_ in r)}
    assert len(qs)==job["n"]+1024
    u1=set(sorted(qs,key=order)[:1024])
    assert len(set(qs)-u1-allowed)>=512
    return qs,rows,allowed,dict(prior=sha(prior/"input.json"),outside_proof_failed=len(set(qs)-u1-allowed),
                                extra_exclusions=len(set(qs)-u1-allowed)-512)


def cohort():
    ids,ptr,_=fit_inputs()
    seen={tuple(sorted(ids[i:j].tolist())) for i,j in zip(ptr[:-1],ptr[1:],strict=True)}
    first={}
    for t in TASKS:
        _,texts,_,rec=data(t)
        assert rec==read(ROOT/f"{t}0.json")["inputs"]
        seen.update(bags(texts))
        first[t]=rec
    for task in TASKS:
        notes={}
        if task=="squad":
            docs_by_id,paragraphs,qs,positive=__import__("development").independent(task)
            used=set.union(*(positive[q] for q in sorted(qs,key=order)[:1024]))
        else:
            qs,rows,allowed,notes=shopping()
        order_ids=sorted(qs,key=order)
        assert digest(order_ids[:1024])==first[task]["ordered_query_ids"]
        keys=bags([qs[q] for q in order_ids])
        picked=[]
        rejected=Counter()
        for q,k in zip(order_ids[1024:],keys[1024:],strict=True):
            if task=="squad" and used.intersection(positive[q]):
                rejected["paragraph"]+=1
            elif task=="esci" and q not in allowed:
                rejected["panel"]+=1
            elif task=="esci" and not any(y=="Exact" for _,_,y in rows[q]):
                rejected["no_positive"]+=1
            elif k in seen:
                rejected["repeated_bag"]+=1
            else:
                seen.add(k)
                picked.append(q)
                if len(picked)==1024:
                    break
        assert len(set(picked))==1024
        if task=="squad":
            docs=[paragraphs[j] for j in docs_by_id]
            assert digest(docs_by_id)==first[task]["ordered_doc_ids"]
            assert hashlib.sha256(b"".join(x.encode()+b"\0" for x in docs)).hexdigest()==first[task]["inputs"]["doc_order"]
            assert not any(used.intersection(positive[q]) for q in picked)
        else:
            titles={}
            labels={}
            positive=defaultdict(set)
            for q in picked:
                for d,title,y in rows[q]:
                    assert labels.setdefault((q,d),y)==y
                    titles[d]=min(titles.get(d,title),title)
                    if y=="Exact":
                        positive[q].add(d)
            docs_by_id=sorted(titles)
            docs=[titles[d] for d in docs_by_id]
            notes["grades"]=dict(Counter(labels.values()))
        assert set(docs_by_id).isdisjoint(picked)
        index={d:i for i,d in enumerate(docs_by_id)}
        gold=[sorted(index[d] for d in positive[q]) for q in picked]
        assert all(gold)
        payload=dict(doc_ids=docs_by_id,docs=docs,ids=picked,texts=[qs[q] for q in picked],gold=gold)
        note=dict(source=sha(__file__),initial=first[task],rejected=dict(rejected),notes=notes,
                  hashes={k:digest(v) for k,v in payload.items()},documents=len(docs),queries=len(picked),
                  duplicate_texts=len(docs)-len(set(docs)),missing=0,self_matches=0)
        yield task,payload,note


if __name__=="__main__":
    HERE.mkdir()
    report={}
    for key,payload,note in cohort():
        print(key,note["notes"],note["rejected"],note["documents"])
        save(HERE/f"{key}.json",payload)
        report[key]=dict(**note,private=sha(HERE/f"{key}.json"))
    save(HERE/"cohort.json",report)
