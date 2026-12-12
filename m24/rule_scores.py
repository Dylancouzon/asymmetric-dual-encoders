"""Time the CPU-only rule encoder separately from exact retrieval."""
import json
import time
from pathlib import Path
import numpy as np

from blocks import tokenize
from compare import SEED,bootstrap
from directions import norm
from rules import OUT,ROOT,flatten,predict,sha,interpret
from screen import TASKS,load_task,exact,TextEmbedding,static
from universal import BASE,MODEL,TOK

ARMS = ("standalone","correction")


def models():
    rec = json.loads((OUT/"meta.json").read_text())
    if (rec["library"]!=sha(ROOT/"rules.dylib") or rec["cpp"]!=sha("m24/rules.cpp")
        or rec["script"]!=sha("m24/rules.py") or sha(BASE/"model.safetensors")!=MODEL):
        raise ValueError("build mismatch")
    loaded = {}
    for name in ARMS:
        path = OUT/(name+".npy")
        if sha(path)!=rec["models"][name]["sha"]:
            raise ValueError("weights")
        loaded[name] = np.load(path)
    fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(BASE),local_files_only=True)
    return rec,loaded,fe,tokenize()


def single(name,s,trees,fe,tok):
    if name=="v1":
        return next(fe.query_embed(s))
    r = predict(trees[name],*flatten([tok.encode(s).ids]))[0]
    if name=="correction":
        r+=next(fe.query_embed(s))
    return norm(r)


def main():
    rec,trees,fe,tok = models()
    rng = np.random.default_rng(SEED)
    report = dict(training=rec,script=sha(__file__),fastembed=sha(static.__file__),
                  scorer=sha("m24/screen.py"),tasks={},status="Exploratory rule encoder, exact retrieval")
    pairs,points,boots,probes = {},[],[],[]
    for task in TASKS:
        d,texts,ids,gold,meta = load_task(task)
        bags = [e.ids for e in tok.encode_batch_fast(texts)]
        x,p = flatten(bags)
        z = np.stack(list(fe.query_embed(texts,batch_size=64)))
        q = {"v1":z,"standalone":norm(predict(trees["standalone"],x,p)),
             "correction":norm(z+predict(trees["correction"],x,p))}
        half = "source" if task in ("squad","esci") else "forums"
        ref = Path(f"m24/u1_{half}.npz")
        results = dict(ref=sha(ref),docs=meta["sha256"],scores={})
        diffs = []
        for name,v in q.items():
            for i in (0,len(texts)-1):
                np.testing.assert_allclose(v[i],single(name,texts[i],trees,fe,tok),atol=1e-6)
            hits,score = exact(v,d,gold)
            if name=="v1":
                with np.load(ref) as f:
                    if ids!=f[task+"_qids"].tolist() or not np.array_equal(np.packbits(hits,axis=1),f[task+"_v1"]):
                        raise ValueError("baseline")
                baseline = score
            else:
                pairs[task+"_"+name] = np.packbits(hits,axis=1)
                diffs.append(score-baseline)
            results["scores"][name] = dict(ndcg=float(score.mean()),delta=float((score-baseline).mean()))
        matrix = np.column_stack(diffs)
        points.append(matrix.mean(0))
        boots.append(bootstrap(task,ids,matrix,rng)[1])
        report["tasks"][task] = results
        print(task,results["scores"],flush=True)
        probes.extend(texts[i] for i in np.random.default_rng(SEED).permutation(len(texts))[:128])
    ci = np.percentile(np.mean(boots,axis=0),[2.5,97.5],axis=0)
    report["macro"] = {arm:[v,*ci[:,i]] for i,(arm,v) in enumerate(zip(ARMS,np.mean(points,axis=0)))}
    timing = {name:[] for name in ("v1",*ARMS)}
    for text in probes[:40]:
        for arm in timing:
            single(arm,text,trees,fe,tok)
    for _ in range(3):
        for i in rng.permutation(len(probes)):
            for arm in rng.permutation(list(timing)):
                start = time.perf_counter_ns()
                single(arm,probes[i],trees,fe,tok)
                timing[arm].append((time.perf_counter_ns()-start)/1e3)
    report["warm_us"] = {k:np.percentile(v,[50,95]).tolist() for k,v in timing.items()}
    print(report["macro"],report["warm_us"])
    with Path("m24/u7.npz").open("xb") as f:
        np.savez_compressed(f,**pairs,**{k+"_us":v for k,v in timing.items()})
    report["paired"] = sha("m24/u7.npz")
    with Path("m24/u7.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
