"""Check paired binary hit receipts, then describe the whole development screen."""
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq
from prepare import sha, SQUAD
from universal import MODEL, TOK

SEED, DRAWS = 20261211, 5000


def bootstrap(task, ids, delta, rng):
    group = np.arange(len(ids))
    if task=="squad":
        table = pq.read_table(SQUAD/"validation-00000-of-00001.parquet",columns=["id","title"])
        by_id = dict(zip(table["id"].to_pylist(),table["title"].to_pylist(),strict=True))
        group = np.unique([by_id[k] for k in ids],return_inverse=True)[1]
    size = np.bincount(group)
    totals = np.zeros((len(size),delta.shape[1]))
    np.add.at(totals, group, delta)
    out = []
    for _ in range(DRAWS//100):
        picks = rng.integers(len(size),size=(100,len(size)))
        out.append(totals[picks].sum(1)/size[picks].sum(1)[:,None])
    return len(size),np.vstack(out)


def main(tags, dest):
    rng = np.random.default_rng(SEED)
    receipts,models,scores,identity,baseline = {},{},{},{},{}
    for tag in tags:
        for half,tasks in [("source",["squad","esci"]),("forums",["physics","programmers"])]:
            name = Path("m24") / f"{tag}_{half}.json"
            receipts[name.name] = sha(name)
            r = json.loads(name.read_text())
            m = r["manifest"]
            if (m["models"]["v1"]!=MODEL or m["inputs"]["tokenizer"]!=TOK or
                list(r["tasks"])!=tasks or sha(name.with_suffix(".npz"))!=r["paired_sha256"]):
                raise ValueError(name)
            with np.load(name.with_suffix(".npz")) as p:
                for task in tasks:
                    rec = r["tasks"][task]
                    qids, counts = p[task+"_qids"],p[task+"_ideal_count"]
                    check = (qids.tolist(),counts.tolist(),rec["inputs"],r["fastembed_static"])
                    if identity.setdefault(task,check)!=check or not (counts>0).all():
                        raise ValueError("unmatched inputs")
                    for arm,model in m["models"].items():
                        if models.setdefault(arm,model)!=model:
                            raise ValueError("unmatched model")
                        binary = np.unpackbits(p[task+"_"+arm],axis=1)[:,:10]
                        w = np.log(2)/np.log(2+np.arange(10))
                        y = (binary*w).sum(1)/w.cumsum()[counts-1]
                        if abs(y.mean()-rec["scores"][arm]["ndcg10"])>1e-12:
                            raise ValueError("metric mismatch")
                        if arm=="v1":
                            if not np.array_equal(baseline.setdefault(task,y),y):
                                raise ValueError("different baseline")
                        else:
                            scores.setdefault(task,{})[arm] = y-baseline[task]
    arms = list(models)[1:]
    report = dict(label="Exploratory. Pointwise intervals only. No release test.",
                  receipts=receipts,script=sha(__file__),seed=SEED,draws=DRAWS,groups={},
                  v1={task:v.mean() for task,v in baseline.items()},arms={arm:{} for arm in arms})
    means,boot = [],[]
    def record(key,values,b):
        ci = np.percentile(b,[2.5,97.5],axis=0)
        for j,arm in enumerate(arms):
            report["arms"][arm][key] = [values[j],*ci[:,j]]
    for task,v in scores.items():
        delta = np.column_stack([v[a] for a in arms])
        n,b = bootstrap(task,identity[task][0],delta,rng)
        report["groups"][task] = n
        means.append(delta.mean(0))
        boot.append(b)
        record(task,means[-1],b)
    record("macro",np.mean(means,0),np.mean(boot,0))
    for j,a in enumerate(arms):
        row = report["arms"][a]
        row["worst"] = min(x[j] for x in means)
        print(f"{a:16}",*[f"{x[j]:+.5f}" for x in means],*[f"{x:+.5f}" for x in row["macro"]])
    with Path(dest).open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main(sys.argv[2:],sys.argv[1])
