"""D18. Independent packed features and first divergent threshold audit."""
from pathlib import Path
from collections import Counter
import numpy as np
from term_quality import Features,models,TermZero,Reference,normalized,matrix,run,evaluate,TASKS,read,sha,N


def diverge(a,b,nodes):
    counts = Counter()
    row = np.arange(len(a))
    for tree in nodes:
        pos = np.zeros(len(row),"i4")
        same = np.ones(len(row),bool)
        for _ in range(6):
            key = tree["key"][pos]
            s = (key>=0)&same
            if not s.any():
                break
            left = a[row,key]<=tree["value"][pos]
            other = b[row,key]<=tree["value"][pos]
            diff = s&(left!=other)
            if diff.any():
                counts.update(map(int,key[diff]))
                same[diff] = False
            pos = np.where(key<0,pos,np.where(left,tree["left"][pos],tree["right"][pos]))
    return counts


def load(rec):
    model = Features()
    enc = TermZero("terms2")
    trees = models({})["full"]
    ref = read(Path("m24/u57.json"))
    if (ref["build"]!=enc.info or ref["paired"]!=sha("m24/u57.npz")
        or ref["script"]!=sha("m24/term_quality.py") or enc.info["u56"]!=sha("m24/u56.json")):
        raise ValueError("U57")
    rec.update(u57=sha("m24/u57.json"),script=sha(__file__),stats={})

    def encode(task,texts,z):
        raw = [e.ids for e in model.f.model.tok.encode_batch_fast(texts)]
        rows = [model.f.parse(r,[True,True,True,False])[0] for r in raw]
        d = np.stack([model.f.model.adjust(model.f.model.parse([k for k in r if k<N])[1]) for r in rows])
        packed = Reference(model,2,enc,rows)
        base = normalized(matrix(rows,len(enc.arrays["features"]))[:,packed.used]@packed.lex+d)
        y = base.copy()
        actual = np.empty_like(y)
        splits = Counter()
        changed = affected = 0
        for start in range(0,len(rows),2048):
            obs,native,coefs = [],[],[]
            for i in range(start,min(start+2048,len(rows))):
                actual[i],seg,x,c,_ = enc.encode(texts[i],inspect=True)
                assert rows[i]==seg
                keys = list(dict.fromkeys(seg[1:-1]))
                if not 0<len(keys)<=32:
                    continue
                order = np.argsort(keys)
                native.append(x[order])
                coefs.append(c[order])
                obs.append((i,*packed.one(seg,base[i])))
            x = np.vstack([v for _,v,_,_ in obs])
            h = np.vstack(native)
            np.testing.assert_allclose(x,h,atol=2.e-5,rtol=0.)
            c = np.vstack(coefs)
            pred = np.empty_like(c)
            for side,(nodes,bias) in enumerate(trees):
                np.testing.assert_array_equal(c[:,side],run(h,nodes,bias).astype("f"))
                pred[:,side] = run(x,nodes,bias)
                splits.update(diverge(x,h,nodes))
            changed += int((pred!=c).sum())
            j = 0
            for i,_,a,b in obs:
                k = j+len(a)
                affected += int(np.any(pred[j:k]!=c[j:k]))
                y[i] = normalized(base[i]+pred[j:k,0]@a+pred[j:k,1]@b)
                j = k
            assert j==len(c)
        delta = np.linalg.norm(y-actual,axis=1)
        if changed!=ref["validation"][task]["terms2"]["branch_differences"]:
            raise ValueError("repeat")
        rec["stats"][task] = dict(coefficients=changed,queries=affected,features=dict(splits),
            l2=np.percentile(delta,[50,95,99,100]).tolist())
        print(task,rec["stats"][task],flush=True)
        return dict(terms2=actual,recomputed=y)
    return encode


if __name__=="__main__":
    evaluate("d18",load,[("recomputed","v1"),("recomputed","terms2")])
    with np.load("m24/d18.npz") as a,np.load("m24/u57.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(a[task+"_terms2"],b[task+"_terms2"])
