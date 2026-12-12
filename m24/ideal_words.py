"""D6. Deliberately evaluation-dependent ideal word coverage. Forbid reuse as training data."""
import json
from pathlib import Path
import sys
import numpy as np

from prepare import ROOT,REV,sha,dataset,get_vectors
from forums import FORUMS,forum
from judgments import norm as words
from blocks import tokenize
from universal import base

OUT = ROOT/"diagnostic_only_words"
UNION = ROOT/"words/union"


def collect():
    import teacher as t
    import torch
    from tokenizers import Tokenizer
    OUT.mkdir(exist_ok=False)
    tok = tokenize()
    prior = Tokenizer.from_file(str(UNION/"tokenizer.json")).get_vocab()
    todo = set()
    inputs = {}
    for task in ("squad","esci",*FORUMS):
        texts = (forum if task in FORUMS else dataset)(task)[1]
        inputs[task] = t.sha_texts(texts)
        for text in texts:
            todo.update(a for a in words(text) if a.isascii() and a.isalpha() and 4<=len(a)<=32 and a not in prior)
    keys = [(a,tok.encode(a).ids[1:-1]) for a in sorted(todo)]
    if t.TEACHER_REV!=REV or any(len(ids)<2 or 100 in ids for _,ids in keys):
        raise ValueError("input")
    print("diagnostic only",len(keys),flush=True)
    v = t.encode([a for a,_ in keys],prefix=t.QUERY_PREFIX,batch_tokens=4096,dtype=torch.float16)
    (OUT/"keys.json").write_text(json.dumps(keys))
    np.save(OUT/"v.npy",v)
    (OUT/"meta.json").write_text(json.dumps(dict(script=sha(__file__),n=len(keys),texts=inputs,
            teacher=t.TEACHER_REV,code=sha("m7src/teacher.py"),keys=sha(OUT/"keys.json"),
            v=sha(OUT/"v.npy"),torch=torch.__version__,prefix=t.QUERY_PREFIX)))


def load(rec):
    import hashlib
    from tokenizers import Tokenizer,AddedToken
    from safetensors.numpy import load_file,save_file
    from directions import norm
    from rule_scores import models
    from rules import flatten,predict
    from screen import TextEmbedding
    from word_repeat import digest
    meta = json.loads((OUT/"meta.json").read_text())
    ref = json.loads(Path("m24/u16.json").read_text())
    if (digest(UNION)!=ref["bundles"]["union"]["files"] or meta["script"]!=sha(__file__) or
        meta["v"]!=sha(OUT/"v.npy") or meta["keys"]!=sha(OUT/"keys.json") or
        ref["paired"]!=sha("m24/u16.npz")):
        raise ValueError("provenance")
    rec.update(label="Diagnostic only. Deliberately uses evaluation vocabulary. Cannot ship or train.",
               parent=sha("m24/u16.json"),probe=meta,coverage={})
    teacher = np.load(OUT/"v.npy")
    single,m = get_vectors("lex_query")
    if m["prefix"]!=meta["prefix"] or m["revision"]!=meta["teacher"]:
        raise ValueError("teacher mismatch")
    keys = json.loads((OUT/"keys.json").read_text())
    w = base()
    for i,(_,ids) in enumerate(keys):
        k,c = np.unique(ids,return_counts=True)
        plain = np.sqrt(c.astype("f"))@w[k]
        teacher[i] = plain+.5*np.linalg.norm(plain+w[101]+w[102])*(teacher[i]-single[ids].mean(0))
    q = load_file(UNION/"model.safetensors")
    n = len(q["weights"])
    scale = np.maximum(np.max(np.abs(teacher),axis=1),1.e-9)/127
    q["embeddings"] = np.vstack([q["embeddings"],np.rint(teacher/scale[:,None]).clip(-127,127).astype("i1")])
    q["weights"] = np.r_[q["weights"],scale]
    save_file(q,str(OUT/"model.safetensors"))
    del q
    tok = Tokenizer.from_file(str(UNION/"tokenizer.json"))
    if tok.add_tokens([AddedToken(a,single_word=True,normalized=True) for a,_ in keys])!=len(keys):
        raise ValueError("additions")
    tok.enable_truncation(max_length=512)
    tok.no_padding()
    tok.save(str(OUT/"tokenizer.json"))
    rec["diagnostic_files"] = digest(OUT)
    enc = {a:TextEmbedding("Qdrant/constella-zero",specific_model_path=str(p.resolve()),local_files_only=True)
           for a,p in (("union",UNION),("ideal",OUT))}
    _,trees,_,original = models()
    def encode(task,texts,z):
        if hashlib.sha256(b"".join(s.encode()+b"\0" for s in texts)).hexdigest()!=meta["texts"][task]:
            raise ValueError("order")
        out = {a:np.stack(list(e.query_embed(texts,batch_size=64))) for a,e in enc.items()}
        changed = np.array([max(e.ids)>=n for e in tok.encode_batch_fast(texts)])
        rec["coverage"][task] = int(changed.sum())
        np.testing.assert_allclose(out["ideal"][~changed],out["union"][~changed],atol=1.e-6)
        correction = predict(trees["correction"],*flatten([e.ids for e in original.encode_batch_fast(texts)]))
        for a in enc:
            out[a+"_rules"] = norm(out[a]+correction)
        return out
    return encode


if __name__=="__main__":
    if sys.argv[1]=="collect":
        collect()
    elif sys.argv[1]=="score":
        from probe_scores import evaluate
        evaluate("d6",load,[("ideal","v1"),("ideal_rules","v1"),("ideal","union"),("ideal_rules","union_rules")])
        with np.load("m24/u16.npz") as old,np.load("m24/d6.npz") as new:
            for k in new.files:
                if k in old:
                    np.testing.assert_array_equal(old[k],new[k])
