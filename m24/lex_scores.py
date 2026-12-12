"""U23. Compare isolated word probes, randomized group effects, and covariance decoding."""
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from scipy.linalg import cho_factor,cho_solve

from directions import norm
from omit_input import PARENT
from prepare import get_vectors,REV
from probe_scores import evaluate
from rank_loss import export
from rule_scores import models
from rules import predict,flatten
from screen import TextEmbedding,TASKS
from universal import ROOT,TOK,sha
from word_repeat import digest

OUT = ROOT/"syn"


def load(rec):
    job = json.loads((OUT/"syn_job.json").read_text())
    r = json.loads((OUT/"syn_receipt.json").read_text())
    if (job["sha"]!=sha(OUT/"vocab.npz") or job["teacher"]!=sha("m7src/teacher.py")
        or job["script"]!=sha("m24/lex_synthetic.py") or job["tokenizer"]!=TOK or job["rev"]!=REV
        or r["job"]!=sha(OUT/"syn_job.json") or r["output"]!=sha(OUT/"syn_out.npz")
        or job["u19"]!=sha("m24/u19.json") or job["seed"]!=20261211
        or r["passes"]!=32 or job["passes"]!=32 or len(set(r["checks"]))!=32
        or digest(PARENT)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]):
        raise ValueError("inputs")
    with np.load(OUT/"vocab.npz") as f:
        idx,ptr,ids = f["idx"],f["ptr"],f["ids"]
    if (job["n"]!=len(idx) or r["groups"]!=(len(idx)+15)//16 or
        not (np.diff(idx)>0).all() or idx[0]<999 or np.arange(len(r["sizes"]))@r["sizes"]!=len(idx)):
        raise ValueError("groups")
    with np.load(OUT/"syn_out.npz") as f:
        sums,cov,iso = f["sums"],f["cov"],f["isolated"]
    common = np.flatnonzero(idx<30522)
    np.testing.assert_array_equal(np.diff(ptr)[common],1)
    np.testing.assert_array_equal(ids[ptr[common]],idx[common])
    docs,info = get_vectors("lex_doc")
    agree = float((docs[idx[common]]*iso[common]).sum(1).min())
    if info["prefix"] or agree<.999 or not np.isfinite(agree):
        raise ValueError("different document encoders")
    rec.update(script=sha(__file__),export=sha("m24/rank_loss.py"),worker=r,job=job,
               common=len(common),min_cosine=agree,lex=info["sha256"],bundles={})
    del docs
    quant = load_file(PARENT/"model.safetensors")
    w = quant["embeddings"][idx]*quant["weights"][idx,None]
    weights = np.linalg.norm(w,axis=1,keepdims=True)
    def build(name,v):
        if not np.isfinite(v).all() or not (np.linalg.norm(v,axis=1)>1.e-8).all():
            raise ValueError("probe")
        rows = norm(.75*norm(w)+.25*norm(v))*weights
        np.testing.assert_allclose(np.linalg.norm(rows,axis=1),weights[:,0],rtol=1.e-5)
        rec["bundles"][name] = export(OUT/name,quant,idx,rows)

    build("iso",iso-iso.mean(0,dtype="d").astype("f"))
    del iso
    build("centroid",sums)
    cov /= r["groups"]*32
    reg = rec["shrinkage"] = float(cov.trace()/1024)
    cov += np.eye(1024)*reg
    chol = cho_factor(cov)
    for i in range(0,len(idx),2048):
        part = sums[i:i+2048]
        part[:] = cho_solve(chol,part.T).T
    build("decoder",sums)
    enc = {n:TextEmbedding("Qdrant/constella-zero",specific_model_path=str(p.resolve()),local_files_only=True)
           for n,p in [("wp64",PARENT)]+[(k,OUT/k) for k in rec["bundles"]]}
    _,trees,_,tok = models()
    def encode(task,texts,z):
        c = predict(trees["correction"],*flatten([e.ids for e in tok.encode_batch_fast(texts)]))
        out = {}
        for name,e in enc.items():
            q = np.stack(list(e.query_embed(texts,batch_size=64)))
            if name in ("wp64","decoder"):
                out[name] = q
            out[name+"_rules"] = norm(q+c)
        return out
    return encode


if __name__=="__main__":
    contrasts = [(name+"_rules",ref) for name in ("iso","centroid","decoder") for ref in ("wp64_rules","v1")]
    evaluate("u23",load,contrasts+[("decoder","wp64"),("decoder","v1")])
    with np.load("m24/u23.npz") as new,np.load("m24/compact_rule.npz") as ref:
        for task in TASKS:
            for arm in ("wp64","wp64_rules"):
                np.testing.assert_array_equal(new[task+"_"+arm],ref[task+"_"+arm])
