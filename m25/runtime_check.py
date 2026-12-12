"""Compare actual FastEmbed CPU vectors across versions on the existing text order."""
import sys
import time
import numpy as np
from providers import source
from nano import ROOT,BASE,sha,read,save,model,norm,digest

HERE=ROOT/"r2"/"repeat"


def run(build):
    start=time.monotonic()
    rec=dict(build=source(build),source=sha(__file__),loader=sha("m25/nano.py"),provider=sha("m25/providers.py"),
             cohort=sha("m25/repeat_cohort.json"),vectors={})
    if build=="main":
        assert rec["build"]=="12fa81769817ab89d6e17735c07ed7e0590a616c"
        other=read(HERE/"cpu-release.json")
        assert other["build"]=="0.9.1" and all(rec[k]==other[k] for k in ("source","loader","provider","cohort"))
    for name,path,receipt in [("nano",BASE,"baseline"),("M6",ROOT/"M6","m6_export")]:
        assert read(f"m25/{receipt}.json")["files"]=={p.name:sha(p) for p in path.iterdir()}
        m=model(path)
        for task in ("squad","esci"):
            ref=read("m25/repeat_cohort.json")[task]
            assert sha(HERE/f"{task}.json")==ref["private"]
            texts=read(HERE/f"{task}.json")["texts"]
            assert digest(texts)==ref["hashes"]["texts"]
            q=np.stack(list(m.query_embed(texts,batch_size=32)))
            assert q.shape==(1024,1024) and q.dtype==np.float32
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1.,rtol=0,atol=1e-5)
            key=f"{name}-{task}"
            p=HERE/f"cpu-{key}.npy"
            if build=="release":
                with p.open("xb") as f:
                    np.save(f,q)
                item=dict(reference=sha(p))
            else:
                assert sha(p)==other["vectors"][key]["reference"]
                x=np.load(p)
                err=float(abs(q-x).max())
                cos=float((norm(q.astype(float))*norm(x.astype(float))).sum(1).min())
                item=dict(reference=sha(p),identical=q.tobytes()==x.tobytes(),error=err,cosine=cos)
                assert err<=1e-5 and cos>=.9999
            print(key,item,flush=True)
            rec["vectors"][key]=item
            assert time.monotonic()-start<120
    save(HERE/f"cpu-{build}.json",rec)


if __name__=="__main__":
    run(sys.argv[1])
