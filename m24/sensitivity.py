"""Repeat the paired comparison with stricter query exclusions."""
import json
import sys
from pathlib import Path

import numpy as np
from paired import read_scores, summarize
from compare import SEED,DRAWS,bootstrap
from prepare import sha


def run(dest):
    rng = np.random.default_rng(SEED)
    report = dict(script=sha(__file__),paired=sha("m24/paired.py"),bootstrap=sha("m24/compare.py"),
                  draws=DRAWS,seed=SEED,receipts={},tasks={},status="Exploratory sensitivity only")
    points,samples,manifests = [],[],{}
    def describe(p,b):
        return {k:summarize(p[i],b[:,i]) for i,k in enumerate(("both_vs_v1","labels_vs_v1","both_vs_labels"))}
    for task in ("squad","esci","physics","programmers"):
        suffix = "source" if task in ("squad","esci") else "forums"
        runs = []
        for tag in ("u5","u5b","u5c"):
            f = Path("m24")/f"{tag}_strict_{suffix}.json"
            ids,v1,(hard,both),m = read_scores(f,task,("labels","every"))
            if (manifests.setdefault(tag,m)!=m or m["inputs"]["data"]["overlap"]!=sha("m24/overlap.json")):
                raise ValueError("model or exclusion mismatch")
            if runs:
                if not np.array_equal(qids,ids) or not np.array_equal(base,v1):
                    raise ValueError("baseline mismatch")
            else:
                qids,base = ids,v1
            runs.append(np.column_stack([both-v1,hard-v1,both-hard]))
            report["receipts"][f.name] = sha(f)
        v = np.mean(runs,axis=0)
        _,b = bootstrap(task,qids,v,rng)
        report["tasks"][task] = describe(v.mean(0),b)
        points.append(v.mean(0))
        samples.append(b)
    report["macro"] = describe(np.mean(points,axis=0),np.mean(samples,axis=0))
    with Path(dest).open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(report["macro"])


if __name__=="__main__":
    run(sys.argv[1])
