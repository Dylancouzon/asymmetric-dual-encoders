"""U35. Directly score compact static models with offline teacher state changes."""
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from directions import norm
from omit_input import PARENT
from orth_input import OUT as CONTROL
from probe_scores import evaluate
from rank_loss import export
from role_inputs import source,OUT as ROLES
from rules import flatten,predict
from rule_scores import models
from screen import TextEmbedding,TASKS
from states_input import OUT,VOCAB,REV,sha
from word_repeat import digest

ARMS = ("natural","contrast","single","shuffle")


def load(rec):
    ref = json.loads(Path("m24/u28.json").read_text())
    report = json.loads((OUT/"states_receipt.json").read_text())
    job = json.loads((OUT/"states_job.json").read_text())
    if (report["job"]!=sha(OUT/"states_job.json") or report["out"]!=sha(OUT/"states_out.npz")
        or job["script"]!=sha("m24/states_input.py") or job["worker"]!=sha("m24/states_worker.py")
        or job["helper"]!=sha("m24/dict_worker.py") or job["teacher"]!=sha("m7src/teacher.py")
        or job["u24"]!=sha("m24/u24.json") or job["u23"]!=sha("m24/u23.json") or job["rev"]!=REV
        or job["input"]!=sha(OUT/"states_input.npz") or job["vocab"]!=sha(VOCAB)
        or sha(ROLES/"bags.npz")!=json.loads(Path("m24/u24.json").read_text())["job"]["inputs"]["bags"]
        or report["prefix"]!=ref["worker"]["prefix"] or min(report["agreement"])<.999
        or digest(CONTROL/"full")!=ref["bundles"]["full"] or sha("m24/u28.npz")!=ref["paired"]
        or digest(PARENT)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]):
        raise ValueError("input")
    with np.load(OUT/"states_input.npz") as x,np.load(VOCAB) as f,np.load(ROLES/"bags.npz") as g:
        check = f["idx"][x["counts"]>=8]
        keep = g["keep"][:128]
    with np.load(OUT/"states_out.npz") as f:
        idx,natural,context,single,probe = (f[k] for k in ("idx","natural","context","single","probe"))
    np.testing.assert_array_equal(check,idx)
    _,teacher = source()
    reference = norm(teacher[keep].astype("f"))
    agree = float(np.min((reference*probe).sum(1)))
    if not agree>.999 or len(idx)!=job["active"]:
        raise ValueError(("prompt",agree))
    quant = load_file(PARENT/"model.safetensors")
    w = quant["embeddings"][idx]*quant["weights"][idx,None]
    length = np.linalg.norm(w,axis=1,keepdims=True)
    rec.update(job=job,worker=report,agreement=agree,script=sha(__file__),export=sha("m24/rank_loss.py"),
               u28=sha("m24/u28.json"),artifacts={},movement={})
    rng = np.random.default_rng(20261215)
    paths = dict(wp64_rules=PARENT,full_rules=CONTROL/"full")
    for name,x in zip(ARMS,(natural,natural-context,single,natural[rng.permutation(len(idx))]),strict=True):
        u = norm(x-x.mean(0))
        rows = length*norm(norm(w)+.25*u)
        np.testing.assert_allclose(np.linalg.norm(rows,axis=1,keepdims=True),length,rtol=1.e-5)
        rec["movement"][name] = float(np.linalg.norm(rows-w)/np.linalg.norm(w))
        paths[name] = OUT/name
        rec["artifacts"][name] = export(paths[name],quant,idx,rows)
    enc = {k:TextEmbedding("Qdrant/constella-zero",specific_model_path=str(p.resolve()),local_files_only=True)
           for k,p in paths.items()}
    _,trees,_,tok = models()
    def encode(task,texts,z):
        c = predict(trees["correction"],*flatten([e.ids for e in tok.encode_batch_fast(texts)]))
        return {k:norm(np.stack(list(fe.query_embed(texts,batch_size=64)))+c) for k,fe in enc.items()}
    return encode


if __name__=="__main__":
    evaluate("u35",load,[(a,b) for a in ARMS for b in ("wp64_rules","full_rules","v1")]+
             [("natural","single"),("contrast","natural"),("natural","shuffle")])
    with np.load("m24/u35.npz") as new,np.load("m24/u28.npz") as ref:
        for task in TASKS:
            for arm in ("wp64_rules","full_rules"):
                np.testing.assert_array_equal(new[task+"_"+arm],ref[task+"_"+arm])
