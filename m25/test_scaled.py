"""Exercise pilot selection and refit outcomes using only temporary synthetic fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import scaled_decision as j
from nano import sha,save,read
import roster


def fixtures(root):
    out=root/"r2"
    out.mkdir()
    for seed in (25,26,27):
        p=out/f"mine-{seed}.npz"
        p.write_bytes(b"fake bank")
        data=dict(sha=sha(p),seed=seed)
        save(p.with_suffix(".json"),data)
        for arm in j.ARMS:
            f=out/f"{arm}-{seed}.npz"
            np.savez_compressed(f,squad=np.zeros((1024,1024),np.int8),esci=np.zeros((1024,1024),np.int8))
            f.with_suffix(".pt").write_bytes(b"fake model")
            save(f.with_suffix(".json"),dict(arm=arm,seed=seed,source=sha("m25/scaled.py"),training=data,
                                             predictions=sha(f),checkpoint=sha(f.with_suffix(".pt")),
                                             queries=dict(esci="e",squad="s")))


def simulated(root,tag,inputs,records,generate):
    paired={}
    tasks={k:dict(baseline=dict(ndcg=.5,inputs=dict(formatted_queries=k[0])),variants={}) for k in ("squad","esci")}
    arms={}
    for row in records.values():
        arm,seed=row["arm"],row["seed"]
        v=arms.setdefault(arm,dict(esci_seeds=[],squad_seeds=[]))
        for k,t in tasks.items():
            score=dict(J1=.002,J2=.00199,J3=.004,J4=.006,J5=.007,J6=-.001)[arm]
            if arm=="J4" and seed==27:
                score=-.001
            if arm=="J5":
                score=-.001 if k=="esci" else .015
            v[k+"_seeds"].append(score)
            v[k]=[float(np.mean(v[k+"_seeds"]))]
            t["variants"].setdefault(arm,{})[str(seed)]=dict(ndcg=.5+score)
            paired[f"{k}_{arm}_{seed}"]=np.full(1024,score)
        v["macro"]=[(v["esci"][0]+v["squad"][0])/2]
    f=root/f"{tag}_delta.npz"
    np.savez_compressed(f,**paired)
    save(root/f"{tag}.json",dict(inputs=inputs,tasks=tasks,arms=arms,source=sha("m25/screen.py"),paired=sha(f)))


def test():
    with TemporaryDirectory() as d:
        root=Path(d)
        fixtures(root)
        with patch.object(j,"ROOT",root),patch.object(j,"OUT",root/"r2"),patch.object(roster,"ROOT",root),patch("stage.ROOT",root),patch.object(j.screen,"evaluate",lambda *args:simulated(root,*args)):
            j.assess("scaled",j.ARMS,[25])
            assert j.eligible()==["J1","J3","J4","J5"]
            j.assess("scaled3",j.eligible(),[25,26,27])
            assert [k for k,v in read(root/"scaled3_stage.json")["decisions"].items() if v["advance"]]==["J3"]
            (root/"r2"/"J1-25.npz").write_bytes(b"changed")
            try:
                j.eligible()
            except AssertionError:
                return
            raise AssertionError("accepted changed predictions")


if __name__=="__main__":
    test()
