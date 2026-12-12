"""U10-U12 bounded probes. All exact scoring stays on the laptop."""
from functools import lru_cache
import json
from pathlib import Path
import sys
import numpy as np

from compare import SEED, DRAWS, bootstrap
from directions import norm
from project import design
from rule_scores import models
from rules import flatten, predict
from screen import TASKS, exact, load_task, static
from studio_input import PACK
from universal import base, BASE, sha


class Parser:
    def __init__(self):
        self.vocab = json.loads((BASE/"tokenizer.json").read_text())["model"]["vocab"]
        self.word = {v:k for k,v in self.vocab.items()}

    @lru_cache(maxsize=32768)
    def segment(self,tokens,compound):
        if len(tokens)<2:
            return tokens
        original = self.word[tokens[0]]+"".join(self.word[t][2:] for t in tokens[1:])
        if not original.isalpha() or len(original)>100:
            return tokens
        n = len(original)
        dp = {n:(0,0,())}
        for i in reversed(range(n)):
            options = []
            for j in range(i+(3 if compound else 1),n+1):
                if j not in dp:
                    continue
                word = ("" if i==0 or compound else "##")+original[i:j]
                if word in self.vocab:
                    size,cost,tail = dp[j]
                    options.append((1+size,cost+(j-i)**2,(self.vocab[word],*tail)))
            if options:
                dp[i] = min(options)
        if 0 not in dp or dp[0][0]>len(tokens):
            return tokens
        chosen = dp[0][2]
        if "".join(self.word[t].removeprefix("##") for t in chosen)!=original:
            raise ValueError("lost characters")
        return chosen

    def parse(self,bag,compound):
        groups = []
        for token in bag[1:-1]:
            if groups and self.word[token].startswith("##"):
                groups[-1].append(token)
            else:
                groups.append([token])
        return [bag[0],*(t for g in groups for t in self.segment(tuple(g),compound)),bag[-1]]


def hadamard(z):
    x = z.copy()
    for i in range(10):
        a,b = np.split(x.reshape(len(z),-1,2**(i+1)),2,axis=2)
        a[:],b[:] = a+b,a-b
    return x/32


def power(z):
    return norm(np.sign(z)*np.sqrt(np.abs(z)))


def local(bags,z,w,parser,sign,stats):
    out = {}
    for name in ("balance","compound"):
        new = [parser.parse(bag,name=="compound") for bag in bags]
        changed = np.asarray([a!=b for a,b in zip(bags,new)])
        stats[name+"_affected"] = int(changed.sum())
        v = z.copy()
        if changed.any():
            v[changed] = norm(design([b for b,c in zip(new,changed) if c])[0]@w)
        out[name] = v
    h = hadamard(z*sign)
    np.testing.assert_allclose(hadamard(h)*sign,z,atol=1.e-6)
    out["power"] = norm(.75*z+.25*power(z))
    out["rotated"] = norm(.75*z+.25*hadamard(power(h))*sign)
    return out


def studio(rec):
    rec["worker"] = job = json.loads((PACK/"run.json").read_text())
    info = json.loads((PACK/"local.json").read_text())
    if (job["script"]!=sha("m24/kernels.py") or job["output"]!=sha(PACK/"output.npz")
        or job["inputs"]!=sha(PACK/"inputs.npz") or job["inputs"]!=info["data"]
        or info["script"]!=sha("m24/studio_input.py") or info["inputs"]!=rec["training"]):
        raise ValueError("worker provenance")
    with np.load(PACK/"inputs.npz") as f,np.load(PACK/"output.npz") as results:
        q,z,t = f["q"],f["z"],f["t"]
        lin,poly = results["linear"],results["poly"]
    # Independent local primal check with the training-only penalty chosen by U9.
    u9 = json.loads(Path("m24/u9.json").read_text())
    if u9["fits"]["linear"]["ridge"]!=job["penalty"]:
        raise ValueError("unequal penalty")
    b = np.linalg.solve(z.T@z+16*np.eye(1024),z.T@(t-z))
    rec["linear_error"] = float(np.max(np.abs(q@b-lin)))
    np.testing.assert_allclose(q@b,lin,atol=2.e-6)
    return q,lin,poly


def main(tag):
    dest = Path("m24")/(tag+".json")
    if tag not in ("u10_11","u12") or dest.exists() or dest.with_suffix(".npz").exists():
        raise ValueError(tag)
    original,trees,fe,tok = models()
    u7 = json.loads(Path("m24/u7.json").read_text())
    if original!=u7["training"] or sha("m24/u7.npz")!=u7["paired"]:
        raise ValueError("U7")
    scripts = "breadth project studio_input directions overlap rules rule_scores compare screen universal blocks prepare forums"
    rec = dict(label="Exploratory. Diagnostic routing and kernels cannot ship.",seed=SEED,draws=DRAWS,
               scripts={n:sha(f"m24/{n}.py") for n in scripts.split()},numpy=np.__version__,
               u7=sha("m24/u7.json"),fastembed=sha(static.__file__),training=original["inputs"],tasks={})
    if tag=="u12":
        inputs,lin,poly = studio(rec)
        names = ("linear","poly")
    else:
        parser,w = Parser(),base()
        sign = np.random.default_rng(SEED).choice([-1,1],1024).astype("f")
        names = ("balance","compound","oracle","power","rotated")
    contrasts = [(a,b) for a in names for b in ("v1","u7")]
    if tag=="u12":
        contrasts.append(("poly","linear"))
    rng = np.random.default_rng(SEED)
    pairs,points,boots = {},[],[]
    offset = 0
    for task in TASKS:
        d,texts,ids,gold,meta = load_task(task)
        bags = [e.ids for e in tok.encode_batch_fast(texts)]
        z = np.stack(list(fe.query_embed(texts,batch_size=64)))
        queries = dict(v1=z,u7=norm(z+predict(trees["correction"],*flatten(bags))))
        stats = rec["tasks"][task] = {}
        if tag=="u12":
            sl = slice(offset,offset+len(z))
            offset = sl.stop
            np.testing.assert_array_equal(inputs[sl],z)
            queries.update(linear=norm(z+lin[sl]),poly=norm(z+poly[sl]))
        else:
            queries.update(local(bags,z,w,parser,sign,stats))
        half = "source" if task in ("squad","esci") else "forums"
        ref = Path(f"m24/u1_{half}.json")
        orig = json.loads(ref.read_text())
        if (orig["paired_sha256"]!=sha(ref.with_suffix(".npz")) or orig["fastembed_static"]!=rec["fastembed"]
            or orig["tasks"][task]["inputs"]!=meta):
            raise ValueError("baseline inputs")
        scores,packed = {},{}
        with np.load(ref.with_suffix(".npz")) as baseline,np.load("m24/u7.npz") as control:
            for k,v in [("qids",ids),("ideal_count",[min(10,len(g)) for g in gold])]:
                np.testing.assert_array_equal(v,baseline[task+"_"+k])
            for name,v in queries.items():
                hits,scores[name] = exact(v,d,gold)
                packed[name] = np.packbits(hits,axis=1)
            np.testing.assert_array_equal(packed["v1"],baseline[task+"_v1"])
            np.testing.assert_array_equal(packed["u7"],control[task+"_correction"])
        if tag=="u10_11":
            pool = ("v1","balance","compound")
            values = np.stack([scores[a] for a in pool])
            scores["oracle"] = values.max(0)
            packed["oracle"] = np.stack([packed[a] for a in pool])[values.argmax(0),np.arange(len(z))]
        for name in names:
            pairs[task+"_"+name] = packed[name]
        change = np.column_stack([scores[a]-scores[b] for a,b in contrasts])
        points.append(change.mean(0))
        n,boot = bootstrap(task,ids,change,rng)
        boots.append(boot)
        stats.update(ref=sha(ref),groups=n,ndcg={a:float(v.mean()) for a,v in scores.items()})
        print(task,stats,flush=True)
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
    main(sys.argv[1])
