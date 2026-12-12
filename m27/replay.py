"""Replay exact relevance summaries independently and compare installed and raw variants."""
from pathlib import Path
import numpy as np
from compare import SEED,bootstrap
from public_words import read,sha,save
from dev import HOME, TASKS, summary,receipt

CASES = "r1 context competition characters order_new order_self morph_new morph_quad target_new novel_target linear codes codes_repeat r9 packed".split()
PAIRS = {
    "lite":("linear","fallback_plus"),"codes":("codes","cross"),"add":("codes","add"),
    "lean":("codes","add"),"hybrid":("r9","gate"),"small":("r9","gate"),
    "tiny":("codes","cross"),"joint":("r9","gate"),"plus":("r9","gate")
}


def replay():
    weight=np.log(2)/np.log(np.arange(2,12))
    raw={}
    receipts={}
    ids={t:receipt(t)[2]["qids"].tolist() for t in TASKS}
    for tag in CASES:
        file=Path("m27",tag+".json")
        src=read(file)
        p=HOME/(tag+".npz")
        if src["private"]!=sha(p) or src["code"]!=sha("m27/dev.py"):
            raise ValueError(tag)
        receipts[tag]=sha(file)
        raw[tag]={}
        with np.load(p) as data:
            for t,task in src["tasks"].items():
                ideal=data[t+"_ideal"].astype(int)
                if len(ideal)!=task["n"] or not ((ideal>0)&(ideal<=10)).all():
                    raise ValueError(t)
                scores=raw[tag][t]={}
                for name,value in task["ndcg"].items():
                    hits=np.unpackbits(data[t+"_"+name],axis=1)
                    if hits[:,10:].any() or np.any(hits.sum(1)>ideal):
                        raise ValueError(name)
                    x=scores[name]=(hits[:,:10]*weight).sum(1)/weight.cumsum()[ideal-1]
                    np.testing.assert_allclose(x.mean(),value,rtol=0,atol=1.e-12)
                if tag!="r1":
                    np.testing.assert_array_equal(scores["v1"],raw["r1"][t]["v1"])
        for key,val in src["four"].items():
            a,b=key.split(" minus ")
            delta=np.mean([(raw[tag][t][a]-raw[tag][t][b]).mean() for t in TASKS])
            np.testing.assert_allclose(delta,val[0],rtol=0,atol=1.e-12)
        print("replayed",tag)
    means,boots=[],[]
    cs=[(key,"raw_"+a+"_"+b) for key,(a,b) in PAIRS.items()]
    rng=np.random.default_rng(SEED)
    for t in (*TASKS,"economics","psychology"):
        d=np.column_stack([raw["packed"][t][key]-raw[a][t][b] for key,(a,b) in PAIRS.items()])
        _,draws=bootstrap(t,ids.get(t,list(range(len(d)))),d,rng)
        means.append(d.mean(0))
        boots.append(draws)
    rec=dict(script=sha(__file__),receipts=receipts,four=summary(means[:4],boots[:4],cs),
             long=summary(means[4:],boots[4:],cs))
    print(rec["four"])
    save(Path("m27/replay.json"),rec)


if __name__=="__main__":
    replay()
