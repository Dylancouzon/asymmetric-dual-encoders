"""U16 and U17. Export document vocabulary and independent pair corrections."""
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from safetensors.numpy import load_file

from directions import norm
from mine_vocab import OUT
from probe_scores import evaluate
from rule_scores import models
from rules import flatten,predict
from screen import TextEmbedding
from universal import BASE,ROOT,base,get_vectors,sha
from word_repeat import compile_extra,digest

WORD = ROOT/"words/word"


def inputs(name,rec):
    rec["script"] = sha(__file__)
    manifest = json.loads((OUT/"meta.json").read_text())
    run = json.loads((OUT/"numeric.json").read_text())
    job = json.loads((OUT/(name+".receipt")).read_text())
    keys = json.loads((OUT/(name+".json")).read_text())
    v = OUT/(name+".npy")
    if (manifest["script"]!=sha("m24/mine_vocab.py") or manifest[name]["sha"]!=sha(OUT/(name+".json"))
        or run["script"]!=sha("m24/vocab_worker.py") or run["teacher"]!=sha("m7src/teacher.py")
        or run["inputs"][name]!=sha(OUT/(name+".ids")) or job["input"]!=sha(OUT/"numeric.json")
        or job["output"]!=sha(v) or job["n"]!=len(keys)
        or json.loads((OUT/(name+".ids")).read_text())!=[ids for _,ids in keys]):
        raise ValueError("source")
    u14 = json.loads(Path("m24/u14.json").read_text())
    if (digest(WORD)!=u14["bundles"]["word"] or sha(WORD.parent/"keys.json")!=u14["word_inputs"]["keys"]
        or u14["paired"]!=sha("m24/u14.npz")):
        raise ValueError("U14")
    rec.update(mining=manifest,job=job,worker=run,parent=sha("m24/u14.json"))
    single,rec["lex"] = get_vectors("lex_query")
    if rec["lex"]["revision"]!=run["rev"] or rec["lex"]["prefix"]!=job["prefix"]:
        raise ValueError("teacher")
    w = base()
    y = np.load(v,mmap_mode="r")
    if y.shape!=(len(keys),1024) or y.dtype!=np.float32:
        raise ValueError("shape")
    quant,scale = np.empty_like(y,dtype="i1"),np.empty(len(keys),"f")
    for i,(_,ids) in enumerate(keys):
        idx,c = np.unique(ids,return_counts=True)
        plain = np.sqrt(c.astype("f"))@w[idx]
        value = .5*np.linalg.norm(plain+w[101]+w[102])*(y[i]-single[ids].mean(0))
        if name=="words":
            value += plain
        scale[i] = max(np.max(np.abs(value)),1.e-9)/127.
        quant[i] = np.rint(value/scale[i]).clip(-127,127).astype("i1")
    if not np.isfinite(scale).all():
        raise ValueError("scale")
    return keys,dict(embeddings=quant,weights=scale)


def encoder(path):
    return TextEmbedding("Qdrant/constella-zero",specific_model_path=str(path.resolve()),local_files_only=True)


def extend(rec):
    keys,delta = inputs("words",rec)
    original = json.loads((WORD.parent/"keys.json").read_text())
    prior = {k:i for i,(k,_) in enumerate(original)}
    new = np.array([i for i,(word,_) in enumerate(keys) if word not in prior])
    overlap = [i for i,(word,_) in enumerate(keys) if word in prior]
    refs = [prior[keys[i][0]] for i in overlap]
    if any(keys[i]!=original[j] for i,j in zip(overlap,refs)):
        raise ValueError("segmentation")
    a = np.load(OUT/"words.npy",mmap_mode="r")[overlap]
    b = np.load(WORD.parent/"teacher.npy",mmap_mode="r")[refs]
    agreement = (a*b).sum(1)
    rec.update(new=len(new),shared=len(refs),cross_device_min=float(agreement.min()),
               cross_device_mean=float(agreement.mean()),bundles={},coverage={})
    if agreement.min()<.999:
        raise ValueError("encoder mismatch")
    names = ["document","union"]
    enc = {"word":encoder(WORD)}
    for name,base_folder,indices,prefix in [
        ("document",BASE,np.arange(len(keys)),[]),("union",WORD,new,[w for w,_ in original])]:
        q = load_file(base_folder/"model.safetensors")
        extra = prefix+[keys[i][0] for i in indices]
        for k in q:
            q[k] = np.concatenate([q[k],delta[k][indices]])
        compile_extra(name,extra,q)
        folder = WORD.parent/name
        rec["bundles"][name] = dict(files=digest(folder),n=len(extra),
                                   bytes=sum((folder/k).stat().st_size for k in digest(folder)))
        enc[name] = encoder(folder)
        del q
        print(name,len(extra),flush=True)
    _,trees,_,tok = models()
    from tokenizers import Tokenizer
    union = Tokenizer.from_file(str(WORD.parent/"union/tokenizer.json"))
    union.enable_truncation(max_length=512)
    union.no_padding()
    def encode(task,texts,z):
        out = {a:np.stack(list(e.query_embed(texts,batch_size=64))) for a,e in enc.items()}
        more = np.array([max(e.ids)>=30522+len(original) for e in union.encode_batch_fast(texts)])
        rec["coverage"][task] = dict(extra=int(more.sum()),n=len(texts))
        np.testing.assert_allclose(out["union"][~more],out["word"][~more],atol=1.e-6)
        correction = predict(trees["correction"],*flatten([e.ids for e in tok.encode_batch_fast(texts)]))
        out["combined"] = norm(out["word"]+correction)
        out["union_rules"] = norm(out["union"]+correction)
        return out
    return encode


def phrases(rec):
    keys,delta = inputs("pairs",rec)
    p = OUT/"phrases.npz"
    with p.open("xb") as f:
        np.savez(f,ids=np.asarray([ids for _,ids in keys],"i4"),**delta)
    rec.update(model=sha(p),size=p.stat().st_size,coverage={})
    with np.load(p) as data:
        index = {tuple(key):i for i,key in enumerate(data["ids"])}
        codes,weights = data["embeddings"],data["weights"]
    if len(index)!=len(keys):
        raise ValueError("duplicates")
    tok = models()[3]
    enc = encoder(WORD)
    def encode(task,texts,z):
        other = np.stack(list(enc.query_embed(texts,batch_size=64)))
        correction = np.zeros_like(z)
        raw = np.empty((len(z),1),"f")
        w = base()
        count = 0
        for i,e in enumerate(tok.encode_batch_fast(texts)):
            ids = e.ids
            idx,c = np.unique(ids,return_counts=True)
            raw[i,0] = np.linalg.norm(np.sqrt(c.astype("f"))@w[idx])
            use = sorted({index[pair] for pair in zip(ids,ids[1:]) if pair in index})
            if use:
                correction[i] = weights[use]@codes[use]
                count += 1
        rec["coverage"][task] = dict(affected=count,n=len(z))
        # Express a single static pair delta in v1 normalized units for both parents.
        change = correction/np.maximum(raw,1.e-8)
        return dict(word=other,phrase=norm(z+change),word_phrase=norm(other+change))
    return encode


if __name__=="__main__":
    tag = sys.argv[1]
    if tag=="u16":
        evaluate(tag,extend,[(a,"v1") for a in ("document","union","word","combined","union_rules")]+
                 [("union","word"),("document","word"),("union_rules","combined"),("union_rules","union")])
    elif tag=="u17":
        evaluate(tag,phrases,[("word","v1"),("phrase","v1"),("word_phrase","v1"),("word_phrase","word")])
    else:
        raise ValueError(tag)
    with np.load(f"m24/{tag}.npz") as src,np.load("m24/u14_repeat.npz") as ref:
        for key in ref.files:
            if key in src:
                np.testing.assert_array_equal(src[key],ref[key])
