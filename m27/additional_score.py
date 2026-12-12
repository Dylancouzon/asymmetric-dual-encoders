"""Exact development pilot. Persist only public aggregates outside private scratch."""
from pathlib import Path
import subprocess, sys, json
import numpy as np
import dev,linear
from additional_data import ROOT, digest

def scores(x,docs):
    assert x.shape==docs.shape and x.dtype==docs.dtype==np.float32
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=1.e-5)
    dots = x.astype("d")@docs.astype("d").T
    rank = (dots>np.diag(dots)[:,None]).sum(1)
    rank += ((dots==np.diag(dots)[:,None])&np.tri(len(x),k=-1,dtype=bool)).sum(1)
    np.testing.assert_array_equal(rank, np.diag(np.argsort(np.argsort(-dots,axis=1,kind="stable"),axis=1)))
    return np.where(rank<10,1/np.log2(rank+2),0.)

def evaluate(site,models,delta,v1):
    path = ROOT/(site+".json")
    vectors = ROOT/(site+".npy")
    stamp = json.loads((ROOT/(site+".stamp")).read_text())
    assert stamp["inputs"]==digest(path) and stamp["vectors"]==digest(vectors)
    assert stamp["script"]==digest(Path("m27/additional_docs.py"))
    assert stamp["processing"]==digest(Path("m27/additional_data.py"))
    data = json.loads(path.read_text())
    docs = np.load(vectors)
    np.testing.assert_allclose(np.linalg.norm(docs,axis=1),1.,atol=1.e-5)
    texts = [x["q"] for x in data]
    outputs = {"v1":np.stack(list(v1.query_embed(texts,batch_size=64)))}
    for key,model in models.items():
        rows = [model.encode(s,True) for s in texts]
        base = np.stack([r[-1] for r in rows])
        shift = np.stack([delta(model,r[1]) for r in rows])
        outputs[key] = dev.normalized(base+shift)
        if key=="lexical_plus":
            outputs["u57"] = np.stack([r[0] for r in rows])
    results = {k:scores(v,docs) for k,v in outputs.items()}
    details = ROOT/(site+".private.npz")
    with details.open("xb") as f:
        np.savez(f,**outputs,**{"score_"+k:v for k,v in results.items()})
    _,labels = np.unique([x["topic"] for x in data],return_inverse=True)
    count = int(labels.max())+1
    rng = np.random.default_rng(20261212)
    ids = rng.integers(0,count,size=(5000,count))
    lengths = np.bincount(labels)[ids].sum(1)
    change={}
    for a,b in (("fallback_plus","v1"),("lexical_plus","v1"),("u57","v1"),
                ("fallback_plus","u57"),("lexical_plus","u57")):
        d = results[a]-results[b]
        bootstrap = np.bincount(labels,weights=d)[ids].sum(1)/lengths
        change[a+" minus "+b] = [float(d.mean()),*np.quantile(bootstrap,[.025,.975]).tolist()]
    record = dict(n=len(data),topics=count,ndcg={k:float(v.mean()) for k,v in results.items()},
                  changes=change)
    (ROOT/(site+".identities")).write_text(json.dumps(dict(stamp=stamp,outputs=digest(details),
        sources={name:digest(Path(name)) for name in ("m27/additional_score.py","m27/linear.py",
            "m27/linear.cpp","m27/dev.py","m24/generalize.py","m24/fastzero_test.py")},pin=dev.PIN)))
    print(site,record)
    return record

if __name__=="__main__":
    fe = dev.HOME/"fastembed-main"
    assert Path(dev.fastembed.__file__).resolve().is_relative_to(fe.resolve())
    assert subprocess.check_output(["git","-C",str(fe),"rev-parse","HEAD"],text=True).strip()==dev.PIN
    assert not subprocess.check_output(["git","-C",str(fe),"status","--porcelain"])
    full = linear.frozen()
    models = dict(fallback_plus=linear.variant(full,disable_words=True),lexical_plus=full)
    shift = linear.bind(ROOT)
    base = dev.control(False)
    for site in sys.argv[1:]:
        assert site in ("irs","cfpb")
        result = evaluate(site,models,shift,base)
        with Path("m27/additional_"+site+".json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
