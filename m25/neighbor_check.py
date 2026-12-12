"""Neighbor fidelity only. No judgments, tuning, or timing."""
import time
import numpy as np
from serve import ROOT,BASE,server,source,read,save,sha,connect,search,digest,PARAM,EXACT
from nano import model


def main():
    start=time.monotonic()
    src=read("m25/m6_timing.json")
    assert source("main")=="12fa81769817ab89d6e17735c07ed7e0590a616c"
    texts=read(ROOT/"panel.json")
    assert len(texts)==128 and {r["panel"] for r in src["runs"]}=={digest(texts)}
    paths={"nano":BASE,"M6":ROOT/"M6"}
    for key,path in paths.items():
        assert {p.name:sha(p) for p in path.iterdir()}==src["metadata"]["artifacts"][key]
    enc=[model(p) for p in paths.values()]
    overlaps=[]
    records=[]
    with server() as (http,grpc,meta,_):
        assert all(src["metadata"][k]==v for k,v in meta.items())
        c=connect(http,grpc)
        try:
            for i,text in enumerate(texts):
                row=[]
                for m in enc:
                    vec=next(m.query_embed(text))
                    a,b=search(c,vec,PARAM),search(c,vec,EXACT)
                    row.append(len(set(a)&set(b))/10)
                    records.append([a,b])
                overlaps.append(row)
                assert time.monotonic()-start<120
                if i in (0,15,63,127):
                    print(i+1,np.mean(overlaps,axis=0))
        finally:
            c.close()
    rng=np.random.default_rng(251212)
    out=dict(timing=sha("m25/m6_timing.json"),source=sha(__file__),worker=sha("m25/serve.py"),ids=digest(records),
             exact=EXACT.model_dump(mode="json"),seed=251212,draws=10000,regions={})
    for name,x in [("prefix",overlaps[:16]),("rest",overlaps[16:]),("all",overlaps)]:
        a,b=np.array(x).T
        d=b-a
        bound=np.percentile(rng.choice(d,(10000,len(d))).mean(1),[2.5,97.5])
        out["regions"][name]=dict(n=len(d),nano=float(a.mean()),m6=float(b.mean()),
                                  difference=[float(d.mean()),*bound.tolist()])
    print(out["regions"])
    save(ROOT/"r2"/"neighbors.json",out)


if __name__=="__main__":
    main()
