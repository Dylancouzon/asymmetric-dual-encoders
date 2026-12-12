"""U14 paired repeats, direct combination, and interleaved latency."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from safetensors.numpy import load_file,save_file
from tokenizers import Tokenizer,AddedToken

from compare import SEED
from directions import norm
from probe_scores import evaluate
from rule_scores import models
from rules import flatten,predict
from screen import TASKS,TextEmbedding
from universal import BASE,base,sha,get_vectors
from words import OUT


def compile_extra(name,words,quant):
    folder = OUT/name
    folder.mkdir(exist_ok=False)
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    if tok.add_tokens([AddedToken(w,normalized=True,single_word=True) for w in words])!=len(words):
        raise ValueError("token count")
    tok.save(str(folder/"tokenizer.json"))
    save_file(quant,str(folder/"model.safetensors"))


def digest(folder):
    return {k:sha(folder/k) for k in ("tokenizer.json","model.safetensors")}


def load(rec):
    rec["builder"] = sha(__file__)
    ref = json.loads(Path("m24/u14.json").read_text())
    rec["parent"] = sha("m24/u14.json")
    if (ref["bundles"]["word"]!=digest(OUT/"word") or ref["word_inputs"]["keys"]!=sha(OUT/"keys.json")
        or ref["word_inputs"]["words"]!=sha(OUT/"teacher.npy") or ref["paired"]!=sha("m24/u14.npz")):
        raise ValueError("parent mismatch")
    keys = json.loads((OUT/"keys.json").read_text())
    group = np.array([hashlib.sha256(w.encode()).digest()[0]&1 for w,_ in keys])
    q = load_file(OUT/"word/model.safetensors")
    rec["sizes"] = {}
    for j,name in enumerate(("even","odd")):
        chosen = np.flatnonzero(group==j)
        idx = np.r_[np.arange(30522),30522+chosen]
        rec["sizes"][name] = len(chosen)
        compile_extra(name,[keys[i][0] for i in chosen],{k:v[idx] for k,v in q.items()})
    w = base()
    single,meta = get_vectors("lex_query")
    if meta!=ref["isolated"]:
        raise ValueError("probe")
    t = np.load(OUT/"teacher.npy")
    for i,(_,ids) in enumerate(keys):
        idx,c = np.unique(ids,return_counts=True)
        word = np.sqrt(c.astype("f"))@w[idx]
        t[i] = word+np.linalg.norm(word+w[101]+w[102])*(t[i]-single[ids].mean(0))
    scale = np.maximum(1.e-9,np.max(np.abs(t),axis=1))/127
    q["embeddings"][30522:] = np.rint(t/scale[:,None]).clip(-127,127).astype("i1")
    q["weights"][30522:] = scale
    compile_extra("unit",[k for k,_ in keys],q)
    del t,q
    _,trees,v1,tok = models()
    tree = trees["correction"]
    enc = {}
    rec["artifacts"] = {}
    for name in ("even","odd","unit","word"):
        folder = OUT/name
        rec["artifacts"][name] = digest(folder)
        enc[name] = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(folder.resolve()),
                                  local_files_only=True)
    rec["bundle_bytes"] = {n:sum((p/k).stat().st_size for k in ("tokenizer.json","model.safetensors"))
                           for n,p in (("v1",BASE),("word",OUT/"word"))}
    sample = []
    def single(name,text):
        if name=="v1":
            return next(v1.query_embed(text))
        v = next(enc["word"].query_embed(text))
        if name=="combined":
            v = norm(v+predict(tree,*flatten([tok.encode(text).ids]))[0])
        return v
    def encode(task,texts,z):
        vectors = {a:np.stack(list(model.query_embed(texts,batch_size=64))) for a,model in enc.items()}
        bags = [e.ids for e in tok.encode_batch_fast(texts)]
        vectors["combined"] = norm(vectors["word"]+predict(tree,*flatten(bags)))
        for i in [0,len(texts)-1]:
            np.testing.assert_allclose(vectors["combined"][i],single("combined",texts[i]),atol=1.e-6)
        sample.extend(texts[i] for i in np.random.default_rng(SEED).permutation(len(texts))[:128])
        if task==TASKS[-1]:
            times = {a:[] for a in ("v1","word","combined")}
            for text in sample[:40]:
                for name in times:
                    single(name,text)
            for repeat in range(3):
                for i,text in enumerate(sample):
                    for j in range(3):
                        name = tuple(times)[(i+j+repeat)%3]
                        start = time.perf_counter_ns()
                        single(name,text)
                        times[name].append((time.perf_counter_ns()-start)/1.e3)
            rec["warm_us_median_p95"] = {a:np.percentile(v,[50,95]).tolist() for a,v in times.items()}
        return vectors
    return encode


if __name__=="__main__":
    evaluate("u14_repeat",load,[(a,"v1") for a in ("word","even","odd","unit","combined")]+
             [("combined","word"),("combined","u7"),("unit","word")])
    with np.load("m24/u14.npz") as ref,np.load("m24/u14_repeat.npz") as out:
        for task in TASKS:
            np.testing.assert_array_equal(ref[task+"_word"],out[task+"_word"])
