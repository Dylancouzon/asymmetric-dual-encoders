"""U14. Compile and test expanded static vocabulary tables."""
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file
from tokenizers import Tokenizer,AddedToken

from directions import norm
from probe_scores import evaluate
from screen import TextEmbedding
from universal import BASE,TOK,base,sha,get_vectors
from words import OUT


def load(rec):
    rec["script"] = sha(__file__)
    rec["word_inputs"] = m = json.loads((OUT/"meta.json").read_text())
    if (m["script"]!=sha("m24/words.py") or m["keys"]!=sha(OUT/"keys.json") or
        m["words"]!=sha(OUT/"teacher.npy") or m["tokenizer"]!=TOK):
        raise ValueError("inputs")
    keys = json.loads((OUT/"keys.json").read_text())
    w = base()
    t = np.load(OUT/"teacher.npy")
    single,rec["isolated"] = get_vectors("lex_query")
    if m["teacher"]!=rec["isolated"]["revision"] or m["prompt"]!=rec["isolated"]["prefix"]:
        raise ValueError("teacher")
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    extra = [AddedToken(k,single_word=True,normalized=True) for k,_ in keys]
    if tok.add_tokens(extra)!=len(keys):
        raise ValueError("addition")
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    for i,e in enumerate(tok.encode_batch_fast([word for word,_ in keys])):
        if e.ids!=[101,len(w)+i,102]:
            raise ValueError("token alignment")
    print("vocabulary",len(keys),flush=True)
    rows = np.empty_like(t)
    for i,(_,ids) in enumerate(keys):
        idx,c = np.unique(ids,return_counts=True)
        rows[i] = np.sqrt(c.astype("f"))@w[idx]
        t[i] -= single[ids].mean(0)
    t *= 0.5*np.linalg.norm(rows+w[101]+w[102],axis=1,keepdims=True)
    orig = load_file(BASE/"model.safetensors")
    models = {}
    rec["bundles"] = {}
    for name,x in (("segment",rows),("word",rows+t)):
        folder = OUT/name
        folder.mkdir(exist_ok=False)
        tok.save(str(folder/"tokenizer.json"))
        scale = np.maximum(np.abs(x).max(1),1.e-9)/127
        codes = np.rint(x/scale[:,None]).clip(-127,127).astype("i1")
        save_file(dict(embeddings=np.vstack([orig["embeddings"],codes]),
                       weights=np.concatenate([orig["weights"],scale])),str(folder/"model.safetensors"))
        rec["bundles"][name] = {k:sha(folder/k) for k in ("model.safetensors","tokenizer.json")}
        models[name] = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(folder.resolve()),
                                     local_files_only=True)
    rec["coverage"] = {}
    def encode(task,texts,z):
        bags = [r.ids for r in tok.encode_batch_fast(texts)]
        mask = np.array([any(i>=len(w) for i in bag) for bag in bags])
        rec["coverage"][task] = dict(affected=int(mask.sum()),total=len(mask))
        out = {}
        for name,encoder in models.items():
            q = np.stack(list(encoder.query_embed(texts,batch_size=64)))
            np.testing.assert_allclose(q[~mask],z[~mask],atol=1.e-6)
            data = load_file(OUT/name/"model.safetensors")
            for i in np.flatnonzero(mask)[:32]:
                idx,c = np.unique(bags[i],return_counts=True)
                v = (np.sqrt(c)*data["weights"][idx])@data["embeddings"][idx]
                np.testing.assert_allclose(norm(v),q[i],atol=1.e-6)
            out[name] = q
        return out
    return encode


if __name__=="__main__":
    evaluate("u14",load,[("segment","v1"),("word","v1"),("word","segment"),("word","u7")])
