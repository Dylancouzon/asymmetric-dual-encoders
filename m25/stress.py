"""Fixed, descriptive robustness panel. Never select on these outputs."""
import re
import numpy as np
from nano import ROOT,model,save,read,sha,digest
import screen
from development import TASKS,data,score


def typo(s):
    for match in sorted(re.finditer(r"[A-Za-z]{4,}",s),key=lambda m:-len(m[0])):
        for i in range(match.start()+1,match.end()-2):
            if s[i]!=s[i+1]:
                return s[:i]+s[i+1]+s[i]+s[i+2:]
    return s


def cases(s):
    return dict(clean=s,typo=typo(s),joined=re.sub(r"(?<=\w)\s+(?=\w)","",s,count=1),
                punctuation="...  "+s.replace(" ","   ")+" ??!",conversation="hey can you help me find this please "+s)


def main():
    rng = np.random.default_rng(251212)
    names = ["nano","layer4"]
    hashes = [sha(ROOT/n/"model.onnx") for n in names]
    assert hashes==[read(ROOT/"baseline.json")["files"]["model.onnx"],read(ROOT/"extra.json")["inputs"]["exports"]["4"]]
    models = [model(ROOT/n) for n in names]
    odd = ["","   ","?!..","#123", "🪴", "API例子 العربية","word "*650]
    for m in models:
        q = np.stack(list(m.query_embed(odd,batch_size=2)))
        assert q.shape==(len(odd),1024)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-5)
    out = dict(scope="stress only",artifacts=hashes,script=sha(__file__),seed=251212,
               draws=10000,edge_shapes_passed=len(odd),tasks={},macro={})
    points,draws,paired = [],[],{}
    for t in TASKS:
        d,texts,gold,meta = data(t)
        assert meta==read(ROOT/f"{t}0.json")["inputs"]
        texts,gold = texts[:256],gold[:256]
        r = {}
        for case in cases(""):
            strings = [cases(s)[case] for s in texts]
            rows = []
            for k,m in zip(names,models,strict=True):
                x = np.stack(list(m.query_embed(strings,batch_size=32)))
                y,detail = score(x,d,gold)
                paired[f"{t}_{case}_{k}"]=y
                rows.append(y)
            if case=="clean":
                clean = rows
                np.testing.assert_allclose(clean[0],np.load(ROOT/f"{t}0.npz")["y"][:256],atol=1e-12)
            r[case] = dict(changed=sum(a!=b for a,b in zip(strings,texts,strict=True)),
                           ordered=digest(strings),ndcg=[float(y.mean()) for y in rows])
            print(t,case,r[case]["changed"],r[case]["ndcg"],flush=True)
        group = [g[0] for g in gold] if t=="squad" else np.arange(len(gold))
        columns = []
        for case in r:
            a,b = [paired[f"{t}_{case}_{n}"] for n in names]
            columns.extend([a-clean[0],b-clean[1],b-a])
        matrix = np.column_stack(columns)
        count,b = screen.bootstrap(group,matrix,rng)
        points.append(matrix.mean(0))
        draws.append(b)
        out["tasks"][t]=dict(n=256,groups=count,cases=r)
    for name,p,b in zip([*TASKS,"macro"],points+[np.mean(points,axis=0)],draws+[np.mean(draws,axis=0)],strict=True):
        for i,case in enumerate(cases("")):
            dst = out["macro"].setdefault(case,{}) if name=="macro" else out["tasks"][name]["cases"][case]
            for j,metric in enumerate(["nano_vs_clean","layer4_vs_clean","layer4_vs_nano"]):
                dst[metric] = screen.estimate(p[3*i+j],b[:,3*i+j])
    with (ROOT/"stress.npz").open("xb") as f:
        np.savez_compressed(f,**paired)
    out["paired"]=sha(ROOT/"stress.npz")
    save(ROOT/"stress.json",out)


if __name__=="__main__":
    main()
