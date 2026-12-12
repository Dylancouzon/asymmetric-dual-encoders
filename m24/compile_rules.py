"""U18. Distill fixed rules into frequent rows of the union vocabulary."""
import json
from pathlib import Path
import shutil
import time
import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from safetensors.numpy import load_file,save_file
from tokenizers import Tokenizer

from compare import SEED
from directions import norm
from judgments import norm as words
from overlap import index,windows
from probe_scores import evaluate
from rule_scores import models
from rules import flatten,predict
from screen import TASKS,TextEmbedding
from universal import ROOT,sha
from word_repeat import digest
from words import FIT,DIGEST

UNION = ROOT/"words/union"
OUT = ROOT/"compiled_rules"


def training(rec):
    if sha(FIT)!=DIGEST:
        raise ValueError("training source")
    tok,questions,short,long,_,bags = index()
    banned = short|long
    texts = json.loads(FIT.read_text())
    eligible = []
    for i in range(0,len(texts),4096):
        batch = texts[i:i+4096]
        for j,(s,e) in enumerate(zip(batch,tok.encode_batch_fast(batch),strict=True)):
            w = words(s)
            if w in questions or windows(w,4)&banned or tuple(sorted(e.ids)) in bags:
                continue
            eligible.append(i+j)
    if len(eligible)!=json.loads(Path("m24/u14.json").read_text())["word_inputs"]["kept"]:
        raise ValueError("screen")
    ids = np.random.default_rng(SEED).choice(eligible,65536,replace=False)
    np.save(OUT/"sample.npy",ids)
    rec.update(n=len(ids),source=DIGEST,sample=sha(OUT/"sample.npy"))
    return [texts[i] for i in ids]


def load(rec):
    OUT.mkdir(exist_ok=False)
    rec["script"] = sha(__file__)
    rec["u16"] = sha("m24/u16.json")
    if digest(UNION)!=json.loads(Path("m24/u16.json").read_text())["bundles"]["union"]["files"]:
        raise ValueError("parent")
    _,trees,v1,tok = models()
    tree = trees["correction"]
    texts = training(rec)
    print("screened",len(texts),flush=True)
    q = load_file(UNION/"model.safetensors")
    added = Tokenizer.from_file(str(UNION/"tokenizer.json"))
    added.no_padding()
    added.enable_truncation(max_length=512)
    flat,ptr = [],[0]
    for e in added.encode_batch_fast(texts):
        flat.extend(e.ids)
        ptr.append(len(flat))
    x = csr_matrix((np.ones(len(flat),"f"),flat,ptr),shape=(len(texts),len(q["weights"])))
    x.sum_duplicates()
    np.sqrt(x.data,out=x.data)
    use = np.flatnonzero(np.asarray(x.sum(0)).ravel()>0)
    raw = x[:,use]@(q["embeddings"][use]*q["weights"][use,None])
    length = np.linalg.norm(raw,axis=1,keepdims=True)
    del raw
    y = predict(tree,*flatten([e.ids for e in tok.encode_batch_fast(texts)]))*length
    active = np.argsort(-np.bincount(flat,minlength=x.shape[1]),kind="stable")[:4096]
    a = x[:,active]
    gram = (a.T@a).toarray().astype("d")
    gram.flat[::len(gram)+1] += 64
    rhs = (a.T@y).astype("d")
    beta = solve(gram,rhs,assume_a="pos")
    rec["relative_error"] = float(np.linalg.norm(gram@beta-rhs)/np.linalg.norm(rhs))
    if rec["relative_error"]>1.e-7:
        raise ValueError("solve")
    print("solved",rec["relative_error"],flush=True)
    def get(folder):
        return TextEmbedding("Qdrant/constella-zero",specific_model_path=str(folder.resolve()),local_files_only=True)
    enc = {"union":get(UNION)}
    rec["models"] = {}
    for name,indices,change in [("bias",np.array([101,102]),y.mean(0)/2),("compiled",active,beta)]:
        folder = OUT/name
        folder.mkdir()
        out = {k:v.copy() for k,v in q.items()}
        rows = q["embeddings"][indices]*q["weights"][indices,None]+change
        scale = np.maximum(np.abs(rows).max(1),1.e-9)/127
        out["embeddings"][indices] = np.rint(rows/scale[:,None]).clip(-127,127).astype("i1")
        out["weights"][indices] = scale
        shutil.copyfile(UNION/"tokenizer.json",folder/"tokenizer.json")
        save_file(out,str(folder/"model.safetensors"))
        del out
        rec["models"][name] = digest(folder)
        enc[name] = get(folder)
    sample = []
    def encode(task,texts,z):
        out = {a:np.stack(list(e.query_embed(texts,batch_size=64))) for a,e in enc.items()}
        correction = predict(tree,*flatten([e.ids for e in tok.encode_batch_fast(texts)]))
        out["union_rules"] = norm(out["union"]+correction)
        sample.extend(texts[i] for i in np.random.default_rng(SEED).permutation(len(texts))[:128])
        if task==TASKS[-1]:
            def one(name,s):
                if name=="v1":
                    return next(v1.query_embed(s))
                if name=="union_rules":
                    return norm(next(enc["union"].query_embed(s))+predict(tree,*flatten([tok.encode(s).ids]))[0])
                return next(enc[name].query_embed(s))
            times = {n:[] for n in ("v1","union","compiled","union_rules")}
            for text in sample[:40]:
                for name in times:
                    one(name,text)
            for rep in range(4):
                for j,text in enumerate(sample):
                    for k in range(4):
                        name = tuple(times)[(j+k+rep)%4]
                        start = time.perf_counter_ns()
                        one(name,text)
                        times[name].append((time.perf_counter_ns()-start)/1000.)
            rec["warm_us_median_p95"] = {n:np.percentile(v,[50,95]).tolist() for n,v in times.items()}
        return out
    return encode


if __name__=="__main__":
    evaluate("u18",load,[(a,b) for a in ("bias","compiled") for b in ("v1","union","union_rules")]+
             [("compiled","bias")])
    with np.load("m24/u16.npz") as ref,np.load("m24/u18.npz") as new:
        for k in new.files:
            if k in ref:
                np.testing.assert_array_equal(ref[k],new[k])
