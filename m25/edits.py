"""Fixed C4 engineering diagnostic. Preserve raw strings where an edit cannot round-trip."""
import random
import sys
import time
import numpy as np
from learn import edit,TOK,OUT,TASKS,data
from nano import ROOT,BASE,model,read,sha,save,digest
from development import score
from screen import bootstrap,estimate


def cases(texts):
    rng=random.Random(251215)
    yield "original",texts
    for k in ("sub","brief"):
        out=[]
        for s in texts:
            row=TOK.encode(s).ids
            new=edit(row,k,rng)
            if new==row:
                out.append(s)
            else:
                text=TOK.decode(new)
                assert TOK.encode(text).ids==new
                out.append(text)
        yield k,out
    yield "suffix",[t+" thanks in advance" for t in texts]


def main():
    start=time.monotonic()
    rng=np.random.default_rng(251212)
    tag=sys.argv[1] if len(sys.argv)>1 else "C4"
    prefix={"C4":"","K2":"idf_","M6":"m6_"}[tag]
    proof=OUT/(prefix+"export.json")
    assert read(proof)["files"]=={f.name:sha(f) for f in (ROOT/tag).iterdir()}
    assert read("m25/baseline.json")["files"]=={f.name:sha(f) for f in BASE.iterdir()}
    encoders=[model(),model(ROOT/tag)]
    stats=dict(source=sha(__file__),export=sha(proof),tasks={},macro={},seed=251212,draws=10000)
    points,boots,scores=[],[],{}
    for task in TASKS:
        d,texts,gold,meta=data(task)
        assert read(ROOT/f"{task}0.json")["inputs"]==meta
        texts,gold=texts[256:512],gold[256:512]
        results={}
        cols=[]
        for name,edited in cases(texts):
            pair=[]
            records=[]
            for i,m in enumerate(encoders):
                q=np.stack(list(m.query_embed(edited,batch_size=32)))
                y,rec=score(q,d,gold)
                if name=="original" and i==0:
                    with np.load(ROOT/f"{task}0.npz") as z:
                        np.testing.assert_allclose(z["y"][256:512],y,atol=1e-12)
                scores[f"{task}_{name}_{i}"]=y
                pair.append(y)
                records.append(rec)
                assert time.monotonic()-start<600
            results[name]=dict(changed=sum(x!=y for x,y in zip(texts,edited)),ids=digest(edited),scores=records)
            cols.append(pair[1]-pair[0])
            print(task,name,results[name]["changed"],cols[-1].mean(),flush=True)
        g=[r[0] for r in gold] if task=="squad" else np.arange(len(gold))
        x=np.column_stack(cols)
        groups,b=bootstrap(g,x,rng)
        points.append(x.mean(0))
        boots.append(b)
        for j,row in enumerate(results.values()):
            row["delta"]=estimate(points[-1][j],b[:,j])
        stats["tasks"][task]=dict(inputs=meta,groups=groups,start=256,end_exclusive=512,results=results)
    for j,k in enumerate(results):
        stats["macro"][k]=estimate(np.mean(points,axis=0)[j],np.mean(boots,axis=0)[:,j])
    print(stats["macro"])
    f=OUT/(prefix+"edits.npz")
    with f.open("xb") as h:
        np.savez_compressed(h,**scores)
    stats["paired"]=sha(f)
    save(OUT/(prefix+"edits.json"),stats)


if __name__=="__main__":
    main()
