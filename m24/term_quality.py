"""U57. Exact packed quality with per-query CPU trace and independent bit unpacking."""
from pathlib import Path
import numpy as np
from term_native import TermZero,OUT,NAMES,N,sha,read
from term_scores import models,run,representations,Features
from public_encoder import normalized,matrix
from public_eval import evaluate,TASKS


def unpack(q,step,bits):
    digits = np.unpackbits(q,axis=1,bitorder="little").reshape(-1,1024,bits)
    code = digits@(2**np.arange(bits))
    signed = code-7 if bits==4 else 2*code-3
    return signed.astype("f")*np.repeat(step,64,axis=1)


class Reference:
    one = Features.one

    def __init__(self,model,bits,enc,rows):
        self.wh,self.mark,self.pieces = model.wh,model.mark,model.pieces
        self.data = s = enc.arrays
        keys = np.unique(np.concatenate(rows))
        self.location = {k:j for j,k in enumerate(keys)}
        self.used = keys
        self.lex = w = np.empty((len(keys),1024),"f")
        self.iso = t = np.empty_like(w)
        base = keys[keys<N]
        w[:len(base)] = s["table"][base]*s["weight"][base,None]
        t[:len(base)] = unpack(s["centers"][base],s["center_scale"][base],4)
        original = model.f.model.w[:N]
        for i in range(len(base),len(keys),512):
            j = keys[i:i+512]-N
            v = unpack(s["extra"][j],s["scale"][j],bits)
            z = unpack(s["rest"][j],s["residual"][j],bits)
            if bits==2:
                parts = [s["piece"][s["ptr"][k]:s["ptr"][k+1]] for k in j]
                v += s["projection"][j,None]*(matrix(parts,N)@original)
                z += s["alpha"][j,None]*normalized(v)
            w[i:i+len(j)],t[i:i+len(j)] = v,z
        self.a,self.b = normalized(w),normalized(t)
        for k in keys:
            np.testing.assert_allclose(s["features"][k],model.item(k)[2],atol=1.e-6,rtol=1.e-6)

    def item(self,k):
        j = self.location[k]
        return self.a[j],self.b[j],self.data["features"][k]


def check(model,name,trees,enc,texts,rows,delta):
    ref = Reference(model,int(name[-1]),enc,rows)
    lexical = matrix(rows,len(enc.arrays["features"]))[:,ref.used]@ref.lex
    base = normalized(lexical+delta)
    y = np.empty_like(base)
    actual = np.empty_like(base)
    stats = dict(count=len(texts),empty=0,skipped=0,terms=0,branch_differences=0,feature_error=0.,vector_error=0.)
    for start in range(0,len(rows),1024):
        logs,coefs,independent = [],[],[]
        for i in range(start,min(len(rows),start+1024)):
            y[i],seg,x,c,actual[i] = enc.encode(texts[i],inspect=True)
            if seg!=rows[i]:
                raise ValueError(("segmentation",name,i))
            distinct = list(dict.fromkeys(seg[1:-1]))
            n = len(distinct)
            if not 0<n<=32:
                stats["empty" if not n else "skipped"]+=1
                np.testing.assert_array_equal(y[i],actual[i])
                continue
            # C++ retains appearance order. The training features use sorted keys.
            order = np.argsort(distinct)
            pred,a,b = ref.one(seg,base[i])
            err = float(np.abs(pred-x[order]).max())
            if not err<2.e-5:
                raise ValueError(("features",name,i,err,np.unravel_index(np.abs(pred-x[order]).argmax(),pred.shape)))
            stats["feature_error"] = max(stats["feature_error"],err)
            stats["terms"]+=n
            logs.append(x[order])
            coefs.append(c[order])
            independent.append(pred)
            vec = normalized(base[i]+c[order,0]@a+c[order,1]@b)
            err = float(np.max(np.abs(vec-y[i])))
            if not err<2.e-6:
                raise ValueError(("output",err))
            stats["vector_error"] = max(stats["vector_error"],err)
        if logs:
            for side,params in enumerate(trees):
                found = np.vstack(coefs)[:,side]
                expected = run(np.vstack(logs),*params).astype("f")
                np.testing.assert_array_equal(found,expected)
                other = run(np.vstack(independent),*params).astype("f")
                stats["branch_differences"]+=int((found!=other).sum())
    np.testing.assert_allclose(base,actual,atol=1.e-6,rtol=0.)
    stats["max_parent_error"] = float(np.max(np.abs(base-actual)))
    return y,actual,stats


def full(model,trees,p,rows):
    y = p.copy()
    for start in range(0,len(rows),1024):
        obs = [model.one(r,v) for r,v in zip(rows[start:start+1024],p[start:start+1024],strict=True)]
        ptr = np.cumsum([0]+[len(d) for d,_,_ in obs])
        x = np.vstack([d for d,_,_ in obs])
        l,r = [run(x,*a).astype("f") for a in trees]
        for j,(_,a,b) in enumerate(obs):
            sl = slice(ptr[j],ptr[j+1])
            y[start+j] = normalized(p[start+j]+l[sl]@a+r[sl]@b)
    return y


def load(rec):
    info = read(OUT/"build.json")
    q = read(Path("m24/u56.json"))
    meta = {}
    trees = models(meta)["full"]
    if (any(sha("m24/"+k)!=h for k,h in info["scripts"].items()) or info["u56"]!=sha("m24/u56.json")
        or q["paired"]!=sha("m24/u56.npz") or meta["meta"]!=q["meta"] or info["u49"]!=sha("m24/u49.json")):
        raise ValueError("inputs")
    model = Features()
    rec.update(script=sha(__file__),build=info,validation={},quality=sha("m24/u56.json"))
    def encode(task,texts,z):
        raw = [e.ids for e in model.f.model.tok.encode_batch_fast(texts)]
        p,rows = representations(model.f,raw)
        d = np.stack([model.f.model.adjust(model.f.model.parse([k for k in r if k<N])[1]) for r in rows])
        out = {}
        if task!="fixtures":
            out.update(trim=p,full=full(model,trees,p,rows))
        stats = rec["validation"][task] = {}
        for k in NAMES:
            enc = TermZero(k)
            y,original,s = check(model,k,trees,enc,texts,rows,d)
            stats[k] = s
            out[k],out["base"+k[-1]] = y,original
            print(task,k,s,flush=True)
            del enc
        return out
    cases = ["","  ","[SEP] [CLS]","test TEST test","qzzqxxz qzzqxxz","東京 你好", "x "*601,
             "a1 2026 🤔 11th","how many cm in one inch?", "Été\nÉté", "a"*300]
    vocab = [model.f.model.labels[k] for k in range(2000,2200) if model.f.model.labels[k].isalpha()]
    for n in (1,2,31,32,33,36,64):
        cases.append(" ".join(vocab[:n]))
    encode("fixtures",cases,None)
    if any(m["empty"]<2 or m["skipped"]<3 for m in rec["validation"]["fixtures"].values()):
        raise ValueError("boundary")
    return encode


if __name__=="__main__":
    evaluate("u57",load,[(k,b) for k in NAMES for b in ("v1","full","base"+k[-1])]+
             [("terms2","terms4"),("base2","trim"),("base4","trim")])
    with np.load("m24/u57.npz") as a,np.load("m24/u56.npz") as b:
        for task in TASKS:
            for k in ("trim","full"):
                np.testing.assert_array_equal(a[task+"_"+k],b[task+"_"+k])
