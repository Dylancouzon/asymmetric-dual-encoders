"""U30. Predict a correction for a word outside the frozen union vocabulary."""
from collections import Counter
from pathlib import Path
import json
import time
import numpy as np
from scipy.sparse import csr_matrix,hstack
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from dict_inputs import split
from directions import norm
from local_zero import PATHS,OUT as LOCAL
from marginal import quantize
from probe_scores import evaluate
from rank_loss import compact_design
from rule_scores import models
from rules import flatten,predict
from screen import TextEmbedding,TASKS
from universal import ROOT,base,sha
from word_repeat import digest

OUT = ROOT/"unseen"
UNION = ROOT/"words/union"
REG = 4


def design(ptr,ids,width):
    lengths = np.diff(ptr)
    if lengths.min()<2:
        raise ValueError("single")
    x = csr_matrix((np.repeat(1/lengths,lengths).astype("f"),ids.copy(),ptr.copy()),shape=(len(lengths),width))
    x.sum_duplicates()
    k = np.column_stack([ids[ptr[:-1]],ids[ptr[1:]-1]]).ravel()
    v = np.tile(np.array([.5,-.5],"f"),len(lengths))
    delta = csr_matrix((v,k,np.arange(0,len(k)+1,2)),shape=x.shape)
    return dict(mean=x,ends=hstack([x,delta],format="csr"))


def solve(x,b):
    gram = (x.T@x).tocsr()
    gram.setdiag(gram.diagonal()+REG)
    gram.sort_indices()
    scale = (1/gram.diagonal())[:,None]
    z = np.zeros_like(b)
    r = b.copy()
    d = scale*r
    rr = np.vdot(r,d)
    errors = []
    energy = np.linalg.norm(b)
    if not energy>0:
        raise ValueError("zero rhs")
    start = time.monotonic()
    for j in range(32):
        q = gram@d
        step = rr/np.vdot(d,q)
        z += step*d
        r -= step*q
        err = float(np.linalg.norm(r)/energy)
        errors.append(err)
        if len(b)>100 and j in (0,1,7,15,23,31):
            print("solver",j+1,err,time.monotonic()-start,flush=True)
        if err<1.e-5:
            break
        c = scale*r
        v = np.vdot(c,r)
        d *= v/rr
        d += c
        rr = v
    actual = float(np.linalg.norm(gram@z-b)/energy)
    if not actual<5.e-4:
        raise ValueError(("residual",actual))
    return z,dict(errors=errors,actual=actual)


def check():
    rng = np.random.default_rng(20261212)
    ids = rng.integers(0,32,size=256,dtype="i4")
    ptr = np.arange(0,257,4,dtype="i4")
    before = ids.copy(),ptr.copy()
    for k,x in design(ptr,ids,32).items():
        np.testing.assert_array_equal(ids,before[0])
        np.testing.assert_array_equal(ptr,before[1])
        plain = np.eye(32)[ids.reshape(-1,4)]
        expected = plain.mean(1)
        if k=="ends":
            expected = np.hstack([expected,.5*(plain[:,0]-plain[:,-1])])
        np.testing.assert_array_equal(x.toarray(),expected)
        b = rng.normal(size=(x.shape[1],16)).astype("f")
        v,_ = solve(x,b)
        a = x.toarray().astype("d")
        ref = np.linalg.solve(a.T@a+np.eye(len(b))*REG,b)
        np.testing.assert_allclose(v,ref,atol=2.e-5)
    print("dense check passed",flush=True)


def fit(rec,w,all_rows):
    with np.load(PATHS["split"]) as f:
        ids,ptr = f["ids"],f["ptr"]
    raw = csr_matrix((np.ones(len(ids),"f"),ids.copy(),ptr.copy()),shape=(len(ptr)-1,len(w)))
    raw.sum_duplicates()
    np.sqrt(raw.data,out=raw.data)
    y = raw@w
    length = np.linalg.norm(y+w[101]+w[102],axis=1,keepdims=True)
    y *= -1
    y += all_rows[30522:]
    y /= length
    ans = {}
    for k,x in design(ptr,ids,len(w)).items():
        support = np.unique(x.indices)
        xf = x[:,support]
        print(k,len(support),flush=True)
        v,stats = solve(xf,xf.T@y)
        beta = np.zeros((x.shape[1],1024),"f")
        beta[support] = v
        q,s = quantize(beta)
        path = OUT/(k+".npz")
        with path.open("xb") as f:
            np.savez(f,q=q,s=s)
        rec["models"][k] = dict(sha=sha(path),solver=stats,n=len(support),bytes=path.stat().st_size)
        ans[k] = q*s[:,None]
    return ans


def load(rec):
    check()
    build = json.loads((LOCAL/"build.json").read_text())
    if (sha(PATHS["split"])!=build["inputs"]["split"] or build!=json.loads(Path("m24/u29.json").read_text())["build"]
        or digest(UNION)!=json.loads(Path("m24/u16.json").read_text())["bundles"]["union"]["files"]):
        raise ValueError("source")
    OUT.mkdir(exist_ok=False)
    rec.update(script=sha(__file__),helpers={k:sha("m24/"+k+".py") for k in ("dict_inputs","marginal","rank_loss")},
               u29=sha("m24/u29.json"),u16=sha("m24/u16.json"),penalty=REG,models={},usage={})
    w = base()
    q = load_file(PATHS["weights"])
    all_rows = q["embeddings"]*q["weights"][:,None]
    np.testing.assert_array_equal(all_rows[:30522],w)
    betas = fit(rec,w,all_rows)
    enc = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(UNION.resolve()),local_files_only=True)
    tok = Tokenizer.from_file(str(PATHS["tokenizer"]))
    tok.enable_truncation(max_length=512)
    tok.no_padding()
    labels = [tok.id_to_token(i) for i in range(len(all_rows))]
    cont = [s.startswith("##") for s in labels]
    _,trees,_,old = models()
    def encode(task,texts,z):
        rows = [e.ids for e in tok.encode_batch_fast(texts)]
        whole = compact_design(rows,len(all_rows))@all_rows
        lengths = np.linalg.norm(whole,axis=1,keepdims=True)
        full = np.stack(list(enc.query_embed(texts,batch_size=64)))
        np.testing.assert_allclose(whole/lengths,full,atol=1.e-6)
        c = predict(trees["correction"],*flatten([e.ids for e in old.encode_batch_fast(texts)]))
        changes = {k:np.zeros_like(full) for k in betas}
        n,m = 0,0
        for i,row in enumerate(rows):
            changed = False
            for g,hits in Counter(split(row,cont)).items():
                if len(g)<2 or max(g)>=30522:
                    continue
                word = labels[g[0]]+"".join(labels[k][2:] for k in g[1:])
                if not (word.isascii() and word.isalpha() and 4<=len(word)<=32):
                    continue
                changed = True
                m+=1
                ids,count = np.unique(g,return_counts=True)
                raw = np.sqrt(count.astype("f"))@w[ids]
                scale = np.sqrt(hits)*np.linalg.norm(raw+w[101]+w[102])
                for k,b in betas.items():
                    correction = b[list(g)].mean(0)
                    if k=="ends":
                        correction += .5*(b[len(w)+g[0]]-b[len(w)+g[-1]])
                    changes[k][i] += scale*correction
            n += changed
        rec["usage"][task] = dict(words=m,affected=n,total=len(texts))
        out = dict(union_rules=norm(full+c))
        for k,v in changes.items():
            update = full.copy()
            active = (v!=0).any(1)
            update[active] = norm(full[active]+v[active]/lengths[active])
            out[k] = norm(update+c)
        return out
    return encode


if __name__=="__main__":
    evaluate("u30",load,[(a,b) for a in ("mean","ends") for b in ("union_rules","v1")]+[("ends","mean")])
    with np.load("m24/u30.npz") as new,np.load("m24/u16.npz") as ref:
        for task in TASKS:
            np.testing.assert_array_equal(new[task+"_union_rules"],ref[task+"_union_rules"])
