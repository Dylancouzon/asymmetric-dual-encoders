"""E6. Retained package on the exact round-one graph and query panel."""
from serve import ROOT,BASE,BGE,CPU,CORE,sha,read,save,server,digest
from providers import MAIN_DIR
import numpy as np
from datetime import datetime,timezone
import os
import sys
import time
import subprocess


def bench(smoke=False):
    label="both-smoke" if smoke else "both-timing"
    frozen=os.getenv("M25_PACKAGE")=="M6"
    candidates=("M6",) if frozen else ("C4","K2")
    if frozen:
        label="m6-current-smoke" if smoke else "m6-timing"
    out=ROOT/"r2"/label
    out.mkdir()
    stamp=time.monotonic()
    panel=read(ROOT/"panel.json")
    assert len(panel)==128 and digest(panel)==read("m25/timing.json")["runs"][0]["panel"]
    artifacts={}
    for name,directory in [("nano",BASE),("bge",BGE)]+[(k,ROOT/k) for k in candidates]:
        files={p.name:sha(p) for p in directory.iterdir() if p.is_file()}
        if name=="bge":
            assert files["model_optimized.onnx"]=="51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431"
        else:
            rec=read("m25/"+{"nano":"baseline","C4":"export","K2":"idf_export","M6":"m6_export"}[name]+".json")
            assert files==rec["files"]
        artifacts[name]=files
    arms=[(b,m,p) for b in ("release","main") for m in ("nano",*candidates) for p in (CPU,CORE)]
    arms.extend((b,"bge",CPU) for b in ("release","main"))
    if smoke:
        arms=[("main","C4",CPU),("release","nano",CPU),("main","K2",CORE),("release","K2",CPU)]
        if frozen:
            arms=[("main","M6",CPU),("release","nano",CPU),("main","M6",CORE),("release","M6",CPU)]
    results=[]
    rng=np.random.default_rng(251216)
    limit=int(os.environ["M25_STOP_UTC"])
    start=time.time()
    with server() as (http,grpc,meta,proc):
        meta.update(artifacts=artifacts,bge_revision=BGE.name,cache="fresh process, shared OS file and compiled caches")
        print("ready",meta["graph"]["version"],flush=True)
        for r in range(1 if smoke else 3):
            for i in rng.permutation(len(arms)):
                b,m,p=arms[i]
                path=out/f"{r}-{i}.json"
                env=dict(os.environ,PYTHONPATH=str(MAIN_DIR.resolve()) if b=="main" else "")
                args=[sys.executable,"m25/serve.py","worker",b,m,p,http,grpc,r,16 if smoke else 128,path]
                budget=min(50.,limit-time.time()-5)
                assert budget>2
                with path.with_suffix(".log").open("x") as log:
                    task=subprocess.run(list(map(str,args)),env=env,stdout=log,stderr=log,timeout=budget)
                print(r,b,m,p,task.returncode,round(time.monotonic()-stamp,1),flush=True)
                if task.returncode:
                    raise RuntimeError(path.with_suffix(".log").read_text()[-700:])
                rec=read(path)
                rec["server_rss"]=proc.memory_info().rss
                results.append(rec)
    save(out/"report.json",dict(source=sha(__file__),worker=sha("m25/serve.py"),seed=251216,
                               start=start,finish=time.time(),metadata=meta,runs=results))


if __name__=="__main__":
    bench(sys.argv[1]=="smoke")
