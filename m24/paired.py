"""Paired differences between U5 training rules on the same four task samples."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

from compare import SEED, DRAWS, bootstrap
from prepare import sha


def read_scores(path,task,arms):
    record = json.loads(path.read_text())
    if sha(path.with_suffix(".npz"))!=record["paired_sha256"]:
        raise ValueError("paired hash")
    with np.load(path.with_suffix(".npz")) as p:
        q = p[task+"_qids"]
        counts = p[task+"_ideal_count"]
        w = 1/np.log2(np.arange(2,12))
        def unpack(arm):
            bits = np.unpackbits(p[task+"_"+arm],axis=1)[:,:10]
            score = (bits*w).sum(1)/w.cumsum()[counts-1]
            if abs(score.mean()-record["tasks"][task]["scores"][arm]["ndcg10"])>1e-12:
                raise ValueError("scores")
            return score
        return q,unpack("v1"),[unpack(a) for a in arms],record["manifest"]


def summarize(d,b):
    return dict(delta=float(np.mean(d)),interval=np.percentile(b,[2.5,97.5]).tolist())


def main(dest):
    report = dict(method=sha(__file__),bootstrap=sha("m24/compare.py"),draws=DRAWS,seed=SEED,
                  status="Exploratory paired comparisons, conditional on training runs.",
                  receipts={},tasks={},macro={})
    tags = ["u5","u5b","u5c"]
    rng = np.random.default_rng(SEED)
    manifest = {}
    points,samples = [],[]
    for task in ("squad","esci","physics","programmers"):
        suffix = "source" if task in ("squad","esci") else "forums"
        all_runs = []
        for tag in tags:
            path = Path("m24")/f"{tag}_{suffix}.json"
            ids,base,(hard,both),m = read_scores(path,task,("labels","every"))
            path2 = Path("m24")/f"{tag}_match_{suffix}.json"
            ids2,base2,(matched,),m2 = read_scores(path2,task,("matched",))
            if (not np.array_equal(ids,ids2) or not np.array_equal(base,base2)
                or manifest.setdefault(tag+"_match",m2)!=m2
                or m2["inputs"]["initial_run"]!=hashlib.sha256(json.dumps(m,indent=2).encode()).hexdigest()):
                raise ValueError("mismatched drift control")
            report["receipts"][path2.name] = sha(path2)
            if manifest.setdefault(tag,m)!=m:
                raise ValueError("changed training outputs")
            report["receipts"][path.name] = sha(path)
            if all_runs:
                if not np.array_equal(ids,qids) or not np.array_equal(base,ref):
                    raise ValueError("changed baseline or query order")
            else:
                qids,ref = ids,base
            all_runs.append(np.column_stack([both-ref,hard-ref,both-hard,matched-ref,both-matched]))
        # Average scores of independently exported models. No ensembling or query routing.
        all_runs.append(np.mean(all_runs,axis=0))
        matrix = np.column_stack(all_runs)
        _,b = bootstrap(task,qids,matrix,rng)
        points.append(matrix.mean(0))
        samples.append(b)
        report["tasks"][task] = describe(matrix.mean(0),b)
    report["macro"] = describe(np.mean(points,axis=0),np.mean(samples,axis=0))
    with Path(dest).open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(report["macro"])


def describe(p,b):
    return {tag:{name:summarize(p[5*i+j],b[:,5*i+j])
             for j,name in enumerate(("both_vs_v1","labels_vs_v1","both_vs_labels","matched_vs_v1","both_vs_matched"))}
             for i,tag in enumerate(("u5","u5b","u5c","mean"))}


if __name__=="__main__":
    main(sys.argv[1])
