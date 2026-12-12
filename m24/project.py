"""U9. Fold linear transfer from isolated Stella vocabulary probes into int8 tables."""
import json
from pathlib import Path
import time
import numpy as np
from safetensors.numpy import load_file
from scipy.linalg import solve
from scipy.sparse import csr_matrix

from compare import SEED, DRAWS, bootstrap
from directions import norm, train_data
from overlap import BANKS, flags, index
from rule_scores import models
from rules import flatten, predict
from screen import load_task, TASKS, exact, TextEmbedding, static
from universal import ROOT, LEX, TOK, base, get_vectors, publish_local, sha

OUT = ROOT/"u9"
ARMS = ("linear","views","order")
PENALTIES = (16.,64.,256.)


def design(bags):
    ptr = np.cumsum([0]+list(map(len,bags)))
    ids = np.concatenate(bags)
    n = ptr[-1]
    def sparse(v):
        a = csr_matrix((v,ids,ptr),shape=(len(bags),30522))
        a.sum_duplicates()
        return a
    ones = np.ones(n,"f")
    x = sparse(ones)
    np.sqrt(x.data,out=x.data)
    lengths = np.diff(ptr)
    pos = np.arange(n)-np.repeat(ptr[:-1],lengths)
    last = np.repeat(lengths-1,lengths)
    sign = np.sign(last-2*pos).astype("f")
    sign[(pos==0)|(pos==last)] = 0
    # Each occurrence carries weight 1/sqrt(total occurrences in this query).
    group = np.repeat(np.arange(len(bags)),lengths)
    _,inv,c = np.unique(group*30522+ids,return_inverse=True,return_counts=True)
    return x,sparse(sign/np.sqrt(c[inv].astype("f")))


def split(rec):
    dev = index()
    rng = np.random.default_rng(SEED)
    validation,bank = [],[]
    for j,(tag,name) in enumerate(BANKS.items()):
        keep,counts = flags(tag,dev)
        if counts!=rec["inputs"][tag]:
            raise ValueError("selection")
        labels = (np.arange(len(keep)) if j==0 else
                  np.asarray(json.loads((ROOT/name/"pairs.json").read_text())[1]))
        _,ids = np.unique(labels[keep],return_inverse=True)
        validation.append(rng.permutation(ids.max()+1)[ids]%5==0)
        bank.extend([j]*len(ids))
    return np.concatenate(validation),np.asarray(bank)


def fit(x,y,z,t,val,bank,record):
    a = np.ascontiguousarray(x[~val])
    gram = a.T@a
    rhs = a.T@y[~val]
    score = {}
    held = x[val]
    for penalty in PENALTIES:
        beta = solve(gram+penalty*np.eye(len(gram),dtype="f"),rhs,assume_a="pos")
        cosine = np.sum(norm(z[val]+held@beta)*t[val],axis=1)
        score[penalty] = float(np.mean([cosine[bank[val]==i].mean() for i in range(4)]))
    best = max(score,key=score.get)
    record.update(validation_cosine=score,ridge=best)
    gram += held.T@held
    gram.flat[::len(gram)+1] += best
    rhs += held.T@y[val]
    beta = solve(gram,rhs,assume_a="pos")
    record["solve_error"] = float(np.linalg.norm(gram@beta-rhs)/np.linalg.norm(rhs))
    if record["solve_error"]>1.e-4:
        raise ValueError("solve")
    return beta


def read(name,rec):
    folder = OUT/name
    if sha(folder/"model.safetensors")!=rec["models"][name] or sha(folder/"tokenizer.json")!=TOK:
        raise ValueError("export mismatch")
    q = load_file(folder/"model.safetensors")
    return q["embeddings"]*q["weights"][:,None]


def train(rec):
    bags,t = train_data(rec["inputs"])
    val,bank = split(rec)
    rec["validation_rows"] = [int(np.sum(val&(bank==j))) for j in range(4)]
    w = base()
    views = [w]
    for name in ("lex_query","lex_doc"):
        probes,meta = get_vectors(name)
        rec[name] = meta
        a = np.zeros_like(w)
        a[LEX] = probes[LEX]-probes[LEX].mean(0)
        a *= np.linalg.norm(w[LEX])/np.linalg.norm(a)
        views.append(a)
    x,p = design(bags)
    raw = x@w
    r = np.linalg.norm(raw,axis=1,keepdims=True)
    z = raw/r
    features = [z,x@views[1]/r,x@views[2]/r,p@w/r]
    for arm,n in zip(ARMS,[1,3,4],strict=True):
        start = time.monotonic()
        a = np.column_stack(features[:n])
        stats = rec["fits"][arm] = {}
        beta = fit(a,t-z,z,t,val,bank,stats)
        parts = np.split(beta,n)
        folded = w.copy()
        for v,b in zip(views,parts):
            folded += v@b
        online = x@folded
        rec["models"][arm] = publish_local(OUT,arm,folded)
        quantized = x@read(arm,rec)
        if arm=="order":
            slope = w@parts[-1]
            online += p@slope
            rec["models"]["slope"] = publish_local(OUT,"slope",slope)
            quantized += p@read("slope",rec)
        ref = norm(z+a@beta)
        stats["max_abs_fold_error"] = float(np.abs(norm(online)-ref).max())
        np.testing.assert_allclose(norm(online),ref,atol=2.e-6)
        stats["quantized_cosine"] = float(np.sum(norm(quantized)*ref,axis=1).mean())
        print(arm,round(time.monotonic()-start,2),stats,flush=True)


def main():
    dest = Path("m24/u9.json")
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    OUT.mkdir(exist_ok=False)
    original,trees,fe,tok = models()
    u7 = json.loads(Path("m24/u7.json").read_text())
    if original!=u7["training"] or sha("m24/u7.npz")!=u7["paired"]:
        raise ValueError("control")
    scripts = "project directions overlap rules rule_scores compare screen universal blocks prepare forums"
    rec = dict(label="Exploratory development. Paired pointwise 95% intervals.",seed=SEED,draws=DRAWS,
               scripts={n:sha(f"m24/{n}.py") for n in scripts.split()},numpy=np.__version__,
               u7=sha("m24/u7.json"),fastembed=sha(static.__file__),inputs={},models={},fits={},tasks={})
    train(rec)
    if rec["inputs"]!=original["inputs"]:
        raise ValueError("training inputs")
    enc = {a:TextEmbedding("Qdrant/constella-zero",specific_model_path=str((OUT/a).resolve()),
                           local_files_only=True) for a in ARMS[:2]}
    order,slope = read("order",rec),read("slope",rec)
    def positional(bags):
        x,p = design(bags)
        return norm(x@order+p@slope)
    probe = positional([e.ids for e in tok.encode_batch_fast(["Python calls Rust","Rust calls Python"])])
    rec["reversal_l2"] = float(np.linalg.norm(probe[0]-probe[1]))
    rng = np.random.default_rng(SEED)
    pairs,points,boots = {},[],[]
    contrasts = [(a,b) for a in (*ARMS,"linear_rules","views_rules") for b in ("v1","u7")]
    contrasts.extend([("views","linear"),("order","views"),("linear_rules","linear"),("views_rules","views")])
    for task in TASKS:
        d,texts,ids,gold,meta = load_task(task)
        bags = [e.ids for e in tok.encode_batch_fast(texts)]
        correction = predict(trees["correction"],*flatten(bags))
        queries = {"v1":np.stack(list(fe.query_embed(texts,batch_size=64))),"order":positional(bags)}
        queries["u7"] = norm(queries["v1"]+correction)
        for arm,encoder in enc.items():
            q = np.stack(list(encoder.query_embed(texts,batch_size=64)))
            np.testing.assert_allclose(q,norm(design(bags)[0]@read(arm,rec)),atol=1.e-6)
            queries[arm] = q
            queries[arm+"_rules"] = norm(q+correction)
        half = "source" if task in ("squad","esci") else "forums"
        ref = Path(f"m24/u1_{half}.json")
        orig = json.loads(ref.read_text())
        if (orig["paired_sha256"]!=sha(ref.with_suffix(".npz")) or orig["fastembed_static"]!=rec["fastembed"]
            or orig["tasks"][task]["inputs"]!=meta):
            raise ValueError("baseline inputs")
        scores = {}
        with np.load(ref.with_suffix(".npz")) as baseline,np.load("m24/u7.npz") as control:
            for k,v in [("qids",ids),("ideal_count",[min(10,len(g)) for g in gold])]:
                np.testing.assert_array_equal(v,baseline[task+"_"+k])
            for name,v in queries.items():
                hits,scores[name] = exact(v,d,gold)
                packed = np.packbits(hits,axis=1)
                if name=="v1":
                    np.testing.assert_array_equal(packed,baseline[task+"_v1"])
                elif name=="u7":
                    np.testing.assert_array_equal(packed,control[task+"_correction"])
                else:
                    pairs[task+"_"+name] = packed
        change = np.column_stack([scores[a]-scores[b] for a,b in contrasts])
        points.append(change.mean(0))
        n,boot = bootstrap(task,ids,change,rng)
        boots.append(boot)
        rec["tasks"][task] = dict(ref=sha(ref),groups=n,ndcg={a:float(v.mean()) for a,v in scores.items()})
        print(task,rec["tasks"][task],flush=True)
    ci = np.percentile(np.mean(boots,axis=0),[2.5,97.5],axis=0)
    rec["changes"] = {a+" minus "+b:[v,*ci[:,i]]
                      for i,((a,b),v) in enumerate(zip(contrasts,np.mean(points,axis=0)))}
    with dest.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,**pairs)
    rec["paired"] = sha(dest.with_suffix(".npz"))
    with dest.open("x") as f:
        json.dump(rec,f,indent=2,allow_nan=False)
    print(json.dumps(rec["changes"]))


if __name__=="__main__":
    main()
