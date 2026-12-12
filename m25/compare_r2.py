"""Collect the complete clean comparison. Never rank on known or stress panels."""
import numpy as np
from nano import ROOT,sha,read,save
from backbone import OUT


def collect():
    out={}
    reports={}
    for report,planned in (("middle",["l6","l8"]),("continued",[f"C{i}" for i in range(1,8)]),
                           ("continued3",["C4","C5","C7"]),("preferences",[f"D{i}" for i in range(1,9)]),
                           ("repair_scores",["H4"]),("multiview",[f"I{i}" for i in range(1,7)]),
                           ("scaled",[f"J{i}" for i in range(1,7)]),("pooling",[f"K{i}" for i in range(1,9)])):
        path=ROOT/f"{report}.json"
        r=read(path)
        assert r["source"]==sha("m25/screen.py") and r["paired"]==sha(ROOT/f"{report}_delta.npz")
        assert set(r["arms"])==set(planned)
        reports[report]=sha(path)
        for name,a in r["arms"].items():
            if name in out:
                assert report=="continued3" and abs(out[name]["mean"][0]-a["seed_means"][0])<1e-12
            means=np.mean([a["squad_seeds"],a["esci_seeds"]],axis=0)
            np.testing.assert_allclose(means,a["seed_means"],rtol=0,atol=1e-12)
            np.testing.assert_allclose(a["macro"][0],means.mean(),rtol=0,atol=1e-12)
            fixed=name in ("K1","K3")
            approved=(fixed or len(means)==3) and a["macro"][0]>=.003 and min(a[t][0] for t in ("squad","esci"))>=0 and means.min()>0
            out[name]=dict(receipt=report,squad=a["squad"],esci=a["esci"],mean=a["macro"],
                           fits=0 if fixed else len(means),seed_sd=a["seed_sd"],repeat=bool(approved))
    assert len(out)==38
    refit=[k for k,v in out.items() if v["fits"]==1 and v["mean"][0]>=.002 and k[0] in "HIJK"]
    print("refits",refit,"repeats",[k for k,v in out.items() if v["repeat"]])
    for k,v in sorted(out.items(),key=lambda p:-p[1]["mean"][0])[:6]:
        print(k,v["mean"],v["squad"][0],v["esci"][0])
    save(OUT/"clean.json",dict(source=sha(__file__),reports=reports,variants=out,needs_refits=refit))


if __name__=="__main__":
    collect()
