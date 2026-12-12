"""Independent paired sensitivity, standard library only for the replay."""
import hashlib
import json
import math
from pathlib import Path
import random
import sys


def prepare():
    import numpy as np
    from nano import ROOT,sha,read,save
    from development import data
    agg = read("m25/stress.json")
    assert sha(ROOT/"stress.npz")==agg["paired"]
    panel = {}
    with np.load(ROOT/"stress.npz") as f:
        for name in ("squad","esci"):
            _,_,gold,_ = data(name)
            groups = {}
            for i,g in enumerate(gold[:256]):
                k = g[0] if name=="squad" else i
                groups.setdefault(k,[]).append([float(f[name+"_"+s][i]) for s in
                    ("clean_nano","typo_nano","clean_layer4","typo_layer4")])
            panel[name]=list(groups.values())
    save(ROOT/"paired.json",panel)


def replay():
    p = Path("paired.json")
    panel = json.loads(p.read_bytes())
    rng = random.Random(98765)
    report = dict(input=hashlib.sha256(p.read_bytes()).hexdigest(),seed=98765,draws=10000)
    means,draws = [],[]
    for name,groups in panel.items():
        assert sum(map(len,groups))==256
        totals = []
        for group in groups:
            assert all(0<=v<=1+1e-12 for row in group for v in row)
            totals.append((len(group),math.fsum(b-a for a,b,c,d in group),
                           math.fsum(d-b for a,b,c,d in group)))
        means.append([math.fsum(x[j] for x in totals)/256 for j in (1,2)])
        report[name]=dict(groups=len(groups),nano_loss=means[-1][0],layer4_change=means[-1][1])
        sample = []
        for _ in range(10000):
            selected = rng.choices(totals,k=len(totals))
            n = sum(row[0] for row in selected)
            sample.append([math.fsum(x[j] for x in selected)/n for j in (1,2)])
        draws.append(sample)
    for j,key in enumerate(["nano_loss","layer4_change"]):
        values = sorted((l[j]+r[j])/2 for l,r in zip(*draws))
        report[key] = [sum(x[j] for x in means)/2,values[249],values[9749]]
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    prepare() if sys.argv[1]=="prepare" else replay()
