"""Exact development evaluator for public inputs. No U7 control or historical build."""
from pathlib import Path
import sys
import numpy as np
from compare import SEED,DRAWS,bootstrap
from screen import exact,load_task,static,TextEmbedding,TASKS
from public_encoder import PublicZero,normalized
from public_words import BASE,MODELS,OUT,tokenizer,read,save,sha


def receipt(task):
    half = "source" if task in ("squad","esci") else "forums"
    ref = Path(f"m24/u1_{half}.json")
    meta = read(ref)
    if (meta["paired_sha256"]!=sha(ref.with_suffix(".npz")) or meta["fastembed_static"]!=sha(static.__file__)
        or meta["manifest"]["models"]["v1"]!=MODELS["model.safetensors"]
        or meta["manifest"]["inputs"]["tokenizer"]!=MODELS["tokenizer.json"]):
        raise ValueError("U1")
    with np.load(ref.with_suffix(".npz")) as f:
        return sha(ref),meta["tasks"][task]["inputs"],{k:f[task+"_"+k] for k in ("qids","ideal_count","v1")}


def summary(means,boots,contrasts):
    ci = np.percentile(np.mean(boots,axis=0),[2.5,97.5],axis=0)
    return {a+" minus "+b:[v,*ci[:,i]] for i,((a,b),v) in enumerate(zip(contrasts,np.mean(means,axis=0),strict=True))}


def verify(tag):
    path = Path("m24")/tag
    rec = read(path.with_suffix(".json"))
    if (rec["seed"]!=SEED or rec["draws"]!=DRAWS or rec["paired"]!=sha(path.with_suffix(".npz"))
        or list(rec["tasks"])!=list(TASKS)):
        raise ValueError("receipt")
    rng = np.random.default_rng(SEED)
    discount = np.log(2.)/np.log(np.arange(2,12))
    means,boots = [],[]
    contrasts = [s.split(" minus ") for s in rec["changes"]]
    with np.load(path.with_suffix(".npz")) as f:
        for task,info in rec["tasks"].items():
            ref,_,control = receipt(task)
            if info["ref"]!=ref:
                raise ValueError("task")
            ideal = control["ideal_count"].astype(int)
            scores = {}
            for name,target in info["ndcg"].items():
                p = control["v1"] if name=="v1" else f[task+"_"+name]
                hits = np.unpackbits(p,axis=1)
                if hits[:,10:].any() or (hits.sum(1)>ideal).any() or min(ideal)<1:
                    raise ValueError("ideal")
                v = (hits[:,:10]*discount).sum(1)/discount.cumsum()[ideal-1]
                np.testing.assert_allclose(v.mean(),target,atol=1.e-12,rtol=0.)
                scores[name] = v
            delta = np.column_stack([scores[a]-scores[b] for a,b in contrasts])
            means.append(delta.mean(0))
            n,draws = bootstrap(task,control["qids"].tolist(),delta,rng)
            if n!=info["groups"]:
                raise ValueError("group count")
            boots.append(draws)
    got = summary(means,boots,contrasts)
    np.testing.assert_allclose(list(got.values()),list(rec["changes"].values()),atol=1.e-12,rtol=0.)
    print(tag,"verified",len(contrasts),"contrasts",flush=True)


def evaluate(tag,loader,contrasts):
    dest = Path("m24")/(tag+".json")
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    tokenizer()
    fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(BASE),local_files_only=True)
    scripts = "public_eval public_words public_encoder compare screen universal prepare forums"
    rec = dict(label="Exploratory. Pointwise intervals. No release test.",seed=SEED,draws=DRAWS,
               scripts={n:sha(f"m24/{n}.py") for n in scripts.split()},numpy=np.__version__,
               v1=MODELS,fastembed=sha(static.__file__),tasks={})
    encode = loader(rec)
    pairs,means,boots = {},[],[]
    rng = np.random.default_rng(SEED)
    for task in TASKS:
        d,texts,ids,gold,meta = load_task(task)
        ref,orig,control = receipt(task)
        if orig!=meta:
            raise ValueError("task inputs")
        np.testing.assert_array_equal(ids,control["qids"])
        np.testing.assert_array_equal([min(10,len(g)) for g in gold],control["ideal_count"])
        z = np.stack(list(fe.query_embed(texts,batch_size=64)))
        candidates = encode(task,texts,z)
        if "v1" in candidates:
            raise ValueError("reserved name")
        scores = {}
        for name,v in dict(v1=z,**candidates).items():
            if v.dtype!=np.float32:
                raise ValueError("dtype")
            hits,scores[name] = exact(v,d,gold)
            packed = np.packbits(hits,axis=1)
            if name=="v1":
                np.testing.assert_array_equal(packed,control["v1"])
            else:
                pairs[task+"_"+name] = packed
        delta = np.column_stack([scores[a]-scores[b] for a,b in contrasts])
        means.append(delta.mean(0))
        n,draws = bootstrap(task,ids,delta,rng)
        boots.append(draws)
        rec["tasks"][task] = dict(ref=ref,groups=n,ndcg={a:float(v.mean()) for a,v in scores.items()})
        print(task,rec["tasks"][task]["ndcg"],flush=True)
    rec["changes"] = summary(means,boots,contrasts)
    with dest.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,**pairs)
    rec["paired"] = sha(dest.with_suffix(".npz"))
    save(dest,rec)
    print(rec["changes"],flush=True)
    verify(tag)


def replay():
    def load(rec):
        model = PublicZero()
        rec.update(build=sha(OUT/"table.json"),model=model.meta)
        def encode(task,texts,z):
            _,x,d = model.parts(texts)
            raw = x@model.w
            return dict(plain=normalized(raw),public=normalized(raw+d))
        return encode
    evaluate("u42_replay",load,[("plain","v1"),("public","v1"),("public","plain")])
    old,new = [read(Path(f"m24/{k}.json")) for k in ("u42","u42_replay")]
    if old["build"]!=new["build"] or old["changes"]!=new["changes"]:
        raise ValueError("contrasts")
    with np.load("m24/u42.npz") as a,np.load("m24/u42_replay.npz") as b:
        if set(a.files)!=set(b.files):
            raise ValueError("arms")
        for key in a.files:
            np.testing.assert_array_equal(a[key],b[key])
    for task in TASKS:
        for name,v in new["tasks"][task]["ndcg"].items():
            if old["tasks"][task]["ndcg"][name]!=v:
                raise ValueError("scores")
    print("U42 identical",flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["replay"]:
        replay()
    else:
        for tag in sys.argv[1:]:
            verify(tag)
