"""U28. Compare centered raw and orthogonal teacher errors at equal movement."""
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

from directions import norm
from omit_input import PARENT
from orth_input import OUT
from probe_scores import evaluate
from rank_loss import export
from rule_scores import models
from rules import predict,flatten
from screen import TextEmbedding,TASKS
from universal import sha,ROOT
from word_repeat import digest


def load(rec):
    r = json.loads((OUT/"orth_receipt.json").read_text())
    inp = json.loads((OUT/"orth_source.json").read_text())
    if (r["job"]!=[sha(OUT/"orth_source.json"),sha("m24/orth_worker.py"),20261212,64]
        or r["output"]!=sha(OUT/"orth_out.npz") or len(set(r["shards"]))!=64 or not r["agreement"]>.999
        or inp["source"]!=sha(ROOT/"syn/vocab.npz") or inp["helper"]!=sha("m24/dict_worker.py")
        or inp["teacher"]!=sha("m7src/teacher.py") or inp["script"]!=sha("m24/orth_input.py")
        or inp["rows"]!=sha(OUT/"orth_rows.npz") or inp["u19"]!=sha("m24/u19.json")
        or digest(PARENT)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]
        or r["prefix"]!=json.loads(Path("m24/u26.json").read_text())["dict_worker"]["prefix"]):
        raise ValueError("training inputs")
    quant = load_file(PARENT/"model.safetensors")
    with np.load(OUT/"orth_rows.npz") as f:
        idx = f["idx"]
        np.testing.assert_array_equal(f["q"],quant["embeddings"][np.r_[101,102,idx]])
        np.testing.assert_array_equal(f["s"],quant["weights"][np.r_[101,102,idx]])
    w = quant["embeddings"][idx]*quant["weights"][idx,None]
    rec.update(script=sha(__file__),export=sha("m24/rank_loss.py"),job=inp,worker=r,bundles={},movement={})
    enc = {}
    def add(name,path):
        enc[name] = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(path.resolve()),local_files_only=True)
    add("wp64",PARENT)
    with np.load(OUT/"orth_out.npz") as f:
        a,b = f["early"].astype("f"),f["late"].astype("f")
        full = f["full"].astype("f")
    rec["agreement"] = float(np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    perp = (a+b)/2
    target = .5*min(np.linalg.norm(full),np.linalg.norm(perp))
    for name,x in [("full",full),("perp",perp),("early",a),("late",b)]:
        if x.shape!=w.shape or not np.isfinite(x).all() or np.linalg.norm(x)<=0:
            raise ValueError("estimate")
        scale = target/np.linalg.norm(x) if name in ("perp","full") else .5
        out = OUT/name
        rec["bundles"][name] = export(out,quant,idx,w+scale*x)
        copy = load_file(out/"model.safetensors")
        difference = copy["embeddings"][idx]*copy["weights"][idx,None]-w
        rec["movement"][name] = dict(scale=float(scale),before=float(scale*np.linalg.norm(x)),
                                    after=float(np.linalg.norm(difference)))
        add(name,out)
    _,trees,_,tok = models()
    def encode(task,texts,z):
        c = predict(trees["correction"],*flatten([e.ids for e in tok.encode_batch_fast(texts)]))
        return {k+"_rules":norm(np.stack(list(fe.query_embed(texts,batch_size=64)))+c) for k,fe in enc.items()}
    return encode


if __name__=="__main__":
    evaluate("u28",load,[(name+"_rules",b) for name in ("full","perp","early","late") for b in ("wp64_rules","v1")]+
             [("perp_rules","full_rules")])
    with np.load("m24/u28.npz") as new,np.load("m24/compact_rule.npz") as ref:
        for task in TASKS:
            np.testing.assert_array_equal(new[task+"_wp64_rules"],ref[task+"_wp64_rules"])
