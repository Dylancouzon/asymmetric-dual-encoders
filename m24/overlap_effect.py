"""D11. Diagnostic only. How much of the effect survives combination?"""
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from control_repeat import OUT
from directions import norm
from edge_effects import OUT as EDGES
from probe_scores import evaluate
from rank_loss import compact_design
import representative
from screen import TASKS,TextEmbedding
from word_check import Frozen
from word_repeat import digest
from prepare import sha

PARENTS = ("ends","with_fallback")


def load(rec):
    ref = json.loads(Path("m24/u32.json").read_text())
    r = json.loads(Path("m24/d10.json").read_text())
    path = OUT/"combination"
    if (ref["paired"]!=sha("m24/u32.npz") or r["paired"]!=sha("m24/d10.npz")
        or ref["composition"]!=sha("m24/word_check.py") or digest(path)!=ref["artifacts"]["combination"]
        or r["interpolation"]!=json.loads((representative.OUT/"meta.json").read_text())
        or r["probe"]!=json.loads((EDGES/"meta.json").read_text())
        or r["interpolation"]["script"]!=sha("m24/representative.py")):
        raise ValueError("input")
    rec.update(script=sha(__file__),d10=sha("m24/d10.json"),u32=sha("m24/u32.json"),
               label="Development probe combinations. No fitting or release.")
    f = Frozen()
    fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(path.resolve()),local_files_only=True)
    q = load_file(path/"model.safetensors")
    w = q["embeddings"]*q["weights"][:,None]
    def encode(task,texts,z):
        _,rows,x,c,d,l = f.components(texts)
        a,b = EDGES/(task+".npy"),representative.OUT/(task+".npy")
        if sha(a)!=r["probe"]["tasks"][task]["sha"] or sha(b)!=r["interpolation"]["tasks"][task]["sha"]:
            raise ValueError("probes")
        ideal = np.load(a)[0]
        approx = np.load(b)[representative.ARMS.index("cross")]
        y = np.stack(list(fe.query_embed(texts,batch_size=64)))
        raw = compact_design(rows,len(w))@w
        np.testing.assert_allclose(norm(raw),y,atol=1.e-6)
        out = {}
        for k,v,length in zip(PARENTS,(x,y),(l,np.linalg.norm(raw,axis=1,keepdims=True)),strict=True):
            out[k] = f.finish(v,c,d,length)
            change = (d!=0).any(1)
            base = v.copy()
            base[change] = norm(v[change]+d[change]/length[change])
            base += c
            np.testing.assert_array_equal(norm(base),out[k])
            out[k+"_ideal"] = norm(base+ideal)
            out[k+"_approx"] = norm(base+approx)
        return out
    return encode


if __name__=="__main__":
    evaluate("d11",load,[(a+k,b) for a in PARENTS for k in ("_ideal","_approx") for b in ("v1",a)]+
             [(a+"_approx",a+"_ideal") for a in PARENTS])
    with np.load("m24/d11.npz") as new,np.load("m24/u32.npz") as old:
        for task in TASKS:
            for name in PARENTS:
                np.testing.assert_array_equal(new[task+"_"+name],old[task+"_"+name])
