"""U19. Bound the cost of an expanded vocabulary without changing FastEmbed."""
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file,save_file
from tokenizers import Tokenizer

from probe_scores import evaluate
from screen import TextEmbedding,TASKS
from universal import ROOT,BASE,sha,base
from word_repeat import compile_extra,digest

DOC = ROOT/"words/document"
SIZES = (16384,32768,65536)


def load(rec):
    rec["script"] = sha(__file__)
    u16 = json.loads(Path("m24/u16.json").read_text())
    rec["parent"] = sha("m24/u16.json")
    path = ROOT/"doc_vocab/words.json"
    base()
    if (digest(DOC)!=u16["bundles"]["document"]["files"] or sha(path)!=u16["mining"]["words"]["sha"]
        or u16["paired"]!=sha("m24/u16.npz")):
        raise ValueError("parent")
    keys = json.loads(path.read_text())
    full = load_file(DOC/"model.safetensors")
    rec["bundles"] = {}
    rec["changes_to_tokenization"] = {}
    dirs = dict(document=DOC)
    for n in SIZES:
        q = {k:v[:30522+n] for k,v in full.items()}
        names = [k for k,_ in keys[:n]]
        if n==32768:
            compile_extra("added32",names,q)
            dirs["added32"] = DOC.parent/"added32"
        label = f"wp{n//1024}"
        folder = dirs[label] = DOC.parent/label
        folder.mkdir(exist_ok=False)
        tok = json.loads((BASE/"tokenizer.json").read_text())
        vocab = tok["model"]["vocab"]
        if len(vocab)!=30522 or set(names)&vocab.keys():
            raise ValueError("vocab")
        vocab.update({k:i+30522 for i,k in enumerate(names)})
        with (folder/"tokenizer.json").open("x") as f:
            json.dump(tok,f,ensure_ascii=False,separators=(",",":"))
        save_file(q,str(folder/"model.safetensors"))
        test = Tokenizer.from_file(str(folder/"tokenizer.json"))
        if any(e.ids!=[101,30522+j,102] for j,e in enumerate(test.encode_batch_fast(names))):
            raise ValueError("index")
    models = {}
    for a,p in dirs.items():
        rec["bundles"][a] = digest(p)
        models[a] = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(p.resolve()),local_files_only=True)
    def encode(task,texts,z):
        out = {a:np.stack(list(m.query_embed(texts,batch_size=64))) for a,m in models.items()}
        rec["changes_to_tokenization"][task] = int(np.sum(np.max(np.abs(out["wp32"]-out["added32"]),axis=1)>1.e-6))
        return out
    return encode


if __name__=="__main__":
    evaluate("u19",load,[(a,b) for a in ("wp16","wp32","wp64","added32") for b in ("v1","document")]+
             [("wp32","added32")])
    with np.load("m24/u16.npz") as ref,np.load("m24/u19.npz") as new:
        for task in TASKS:
            np.testing.assert_array_equal(ref[task+"_document"],new[task+"_document"])
