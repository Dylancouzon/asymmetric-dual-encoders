"""D16. How much would switching to the full teacher help on directional triggers?"""
from operator_bound import Path,trigger,TASKS,receipt,load_task,np,read,save,sha


def main():
    parent = read(Path("m24/d16.json"))
    a,b = [read(Path("m24/"+k+".json")) for k in ("d5","u52")]
    if (parent["script"]!=sha("m24/operator_bound.py") or parent["u52"]!=sha("m24/u52.json") or
        a["paired"]!=sha("m24/d5.npz") or b["paired"]!=sha("m24/u52.npz")):
        raise ValueError("references")
    info = dict(d16=sha("m24/d16.json"),d5=sha("m24/d5.json"),script=sha(__file__),tasks={},
                label="Privileged selection between teacher and parent. Diagnostic only.")
    d = 1/np.log2(np.arange(2,12))
    with np.load("m24/d5.npz") as t,np.load("m24/u52.npz") as m:
        for task in TASKS:
            ref,inputs,base = receipt(task)
            _,texts,ids,_,meta = load_task(task)
            if meta!=inputs or not ref==a["tasks"][task]["ref"]==b["tasks"][task]["ref"]:
                raise ValueError("alignment")
            np.testing.assert_array_equal(base["qids"],ids)
            mask = np.array(list(map(trigger,texts)))
            if int(mask.sum())!=parent["tasks"][task]["matched"]:
                raise ValueError("mask")
            scores = {}
            for name,file,r in (("stella",t,a),("trim",m,b)):
                hits = np.unpackbits(file[task+"_"+name],axis=1)[:,:10]
                y = scores[name] = (d*hits).sum(1)/d.cumsum()[base["ideal_count"].astype(int)-1]
                np.testing.assert_allclose(y.mean(),r["tasks"][task]["ndcg"][name],atol=1.e-12,rtol=0.)
            delta = mask*(scores["stella"]-scores["trim"])
            info["tasks"][task] = dict(teacher=float(delta.mean()),oracle=float(np.maximum(delta,0).mean()))
    for k in ("teacher","oracle"):
        info[k] = float(np.mean([v[k] for v in info["tasks"].values()]))
    save(Path("m24/d16_teacher.json"),info)
    print(info)


if __name__=="__main__":
    main()
