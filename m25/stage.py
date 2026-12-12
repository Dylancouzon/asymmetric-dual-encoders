"""Authoritative R2 development gates. Ignore the legacy raw screen's advance field."""
import sys
import numpy as np
from nano import ROOT,read,save,sha


def decision(report,prior=None):
    seeds=[25] if prior is None else [25,26,27]
    out={}
    for arm,a in report["arms"].items():
        assert arm[0] in "CD" and len(a["seed_means"])==len(seeds)
        rows=[report["inputs"]["records"][f"{arm}-{seed}"] for seed in seeds]
        assert [r["seed"] for r in rows]==seeds and all(r["arm"]==arm for r in rows)
        if arm=="C2":
            assert "gradcheck" in rows[0]
        tasks=("squad","esci")
        for task in tasks:
            assert set(report["tasks"][task]["variants"][arm])==set(map(str,seeds))
            np.testing.assert_allclose(a[task][0],np.mean(a[task+"_seeds"]),rtol=0,atol=1e-12)
        means=np.mean([a[t+"_seeds"] for t in tasks],axis=0)
        np.testing.assert_allclose(means,a["seed_means"],atol=1e-12,rtol=0)
        np.testing.assert_allclose(means.mean(),a["macro"][0],atol=1e-12,rtol=0)
        spell=None
        if arm[0]=="C":
            spell=[np.mean([p["cosine"]-b["cosine"] for p,b in zip(r["post"]["sub"],r["base"]["sub"],strict=True)]).item() for r in rows]
        refit=bool(means[0]>=.002 or (spell and spell[0]>.005 and min(a[t+"_seeds"][0] for t in tasks)>-.010))
        if prior is not None:
            pilot=prior["arms"][arm]
            assert refit and pilot["refit"] and pilot["first"]==rows[0]["predictions"]
        follow=bool(len(seeds)==3 and means.mean()>=.003 and min(a[t][0] for t in tasks)>=0 and means.min()>0)
        out[arm]=dict(first=rows[0]["predictions"],seeds=seeds,spelling=spell,refit=refit,
                      conservative_parameters=34540672,advance=follow)
    return out


def check(tag):
    path=ROOT/f"{tag}.json"
    assert read(path)["paired"]==sha(ROOT/f"{tag}_delta.npz")
    return path


def required(pilot):
    path=ROOT/f"{pilot}_stage.json"
    s=read(path)
    assert s["source"]==sha(__file__) and s["input"]==sha(check(pilot))
    return s


def authorize(arm,seed):
    if seed==25:
        return
    assert seed in (26,27)
    s=required({"C":"continued","D":"preferences"}[arm[0]])
    assert s["arms"][arm]["refit"]


if __name__=="__main__":
    tag=sys.argv[1]
    prior=required(sys.argv[2]) if len(sys.argv)>2 else None
    path=check(tag)
    out=decision(read(path),prior)
    if prior:
        assert set(out)=={k for k,v in prior["arms"].items() if v["refit"]}
    receipt=dict(input=sha(path),source=sha(__file__),arms=out,prior=prior and prior["input"])
    save(ROOT/f"{tag}_stage.json",receipt)
    for k,v in out.items():
        print(k,v["spelling"],v["refit"],v["advance"])
