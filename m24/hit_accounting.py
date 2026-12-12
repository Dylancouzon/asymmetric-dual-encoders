"""D21. Explain frozen score changes without running either retrieval system."""
from pathlib import Path
import sys
import numpy as np
from transfer import ndcg,read,save,sha,TASKS


def account(a,b,ideal,fallback,expected):
    change = ndcg(b,ideal)-ndcg(a,ideal)
    if abs(change.mean()-expected)>1.e-12:
        raise ValueError("score")
    x = a.any(1)
    y = b.any(1)
    masks = dict(new=~x&y,lost=x&~y,both=x&y,neither=~x&~y)
    if fallback.shape!=x.shape or fallback.dtype!=bool or not np.all(sum(masks.values())==1):
        raise ValueError("partition")
    masks.update(fallback=fallback,active=~fallback)
    values = {k:dict(n=int(v.sum()),contribution=float(change[v].sum()/len(x))) for k,v in masks.items()}
    for keys in (("new","lost","both","neither"),("fallback","active")):
        if abs(sum(values[k]["contribution"] for k in keys)-expected)>1.e-12:
            raise ValueError("sum")
    return values


def main(name):
    root = Path("m24")
    path = root/(name+".json")
    source = read(path)
    if source["paired"]!=sha(path.with_suffix(".npz")):
        raise ValueError("paired")
    rec = dict(script=sha(__file__),helper=sha("m24/transfer.py"),source=sha(path),results={})
    with np.load(path.with_suffix(".npz")) as f:
        if name=="t1":
            for k in TASKS:
                n = f[k+"_terms"]
                flag = (n==0)|(n>32)
                if int(flag.sum())!=source["tasks"][k]["fallback"]:
                    raise ValueError("boundary")
                rec["results"][k] = account(f[k+"_v1"],f[k+"_terms2"],f[k+"_ideal"],flag,
                                             source["results"]["tasks"][k]["delta"])
        else:
            # The enterprise query job recorded only a count. Recover the mask from the same
            # deterministic segmentation and require exact bitwise parity with frozen vectors.
            import enterprise as e
            import pyarrow.parquet as pq
            from transfer import encoders
            if sha(e.Q)!=e.QUESTIONS or sha(e.DATA/"vectors.npy")!=source["job"]["vectors"]:
                raise ValueError("query hashes")
            rows = pq.read_table(e.Q,columns=["question_id","question","expected_doc_ids"]).to_pylist()
            texts = [v["question"] for v in sorted(rows,key=lambda r:r["question_id"]) if v["expected_doc_ids"]]
            if e.digest(texts)!=source["job"]["texts"]:
                raise ValueError("query alignment")
            _,run = encoders()
            vectors,n = run(texts)
            np.testing.assert_array_equal(np.stack(vectors).view("u4"),np.load(e.DATA/"vectors.npy").view("u4"))
            flag = (n==0)|(n>32)
            if int(flag.sum())!=source["job"]["fallback"]:
                raise ValueError("boundary")
            rec.update(enterprise=sha("m24/enterprise.py"),mask=flag.tolist())
            for k,r in source["results"]["cases"].items():
                rec["results"][k] = account(f[k+"_v1"],f[k+"_terms2"],f[k+"_ideal"],flag,r["delta"])
    save(root/("d21_"+name+".json"),rec)
    print(rec["results"])


if __name__=="__main__":
    if sys.argv[1:] not in (["t1"],["t2_bounds"]):
        raise SystemExit("t1 or t2_bounds")
    main(sys.argv[1])
