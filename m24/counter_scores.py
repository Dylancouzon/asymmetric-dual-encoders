"""Quantize and run the frozen synthetic tables with FastEmbed."""
import json
import numpy as np
from safetensors.numpy import load_file,save_file

from counterfactual import OUT,FRAMES
from directions import norm
from probe_scores import evaluate
from screen import TextEmbedding
from universal import BASE,TOK,base,sha,LEX,get_vectors


def build(rec):
    rec["builder"] = sha(__file__)
    rec["frames"] = m = json.loads((OUT/"frames.json").read_text())
    if (m["script"]!=sha("m24/counterfactual.py") or m["tokenizer"]!=TOK or
        m["code"]!=sha("m7src/teacher.py")):
        raise ValueError("producer")
    orig = load_file(BASE/"model.safetensors")
    w = base()[LEX]
    y = np.zeros_like(w)
    for i,name in enumerate(FRAMES):
        p = OUT/f"frame{i}.npy"
        if sha(p)!=m["files"][name]["sha"]:
            raise ValueError("teacher")
        x = np.load(p)
        y += (x-x.mean(0))/len(FRAMES)
    single,rec["isolated"] = get_vectors("lex_query")
    if m["teacher"]!=rec["isolated"]["revision"] or m["prefix"]!=rec["isolated"]["prefix"]:
        raise ValueError("alignment")
    single = single[LEX]-single[LEX].mean(0)
    encoders = {}
    rec["models"] = {}
    for name,features in (("isolated",single),("contexts",y)):
        folder = OUT/name
        folder.mkdir(exist_ok=False)
        rows = norm(norm(w)+.25*norm(features))*np.linalg.norm(w,axis=1,keepdims=True)
        if not np.isfinite(rows).all():
            raise ValueError("nonfinite")
        q = {k:v.copy() for k,v in orig.items()}
        scale = np.maximum(np.abs(rows).max(1),1.e-9)/127
        q["weights"][LEX] = scale
        q["embeddings"][LEX] = np.rint(rows/scale[:,None]).clip(-127,127).astype("i1")
        save_file(q,str(folder/"model.safetensors"))
        (folder/"tokenizer.json").write_bytes((BASE/"tokenizer.json").read_bytes())
        rec["models"][name] = sha(folder/"model.safetensors")
        for k,v in load_file(folder/"model.safetensors").items():
            np.testing.assert_array_equal(v[:LEX.start],orig[k][:LEX.start])
        encoders[name] = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(folder.resolve()),
                                       local_files_only=True)
    def encode(task,texts,z):
        return {name:np.stack(list(e.query_embed(texts,batch_size=64))) for name,e in encoders.items()}
    return encode


if __name__=="__main__":
    evaluate("u15",build,[(a,b) for a in ("isolated","contexts") for b in ("v1","u7")]+
             [("contexts","isolated")])
