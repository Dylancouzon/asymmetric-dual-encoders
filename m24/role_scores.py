"""U24. Exact screen with three forms of conditional lexical regression."""
import json
from pathlib import Path
import numpy as np

from directions import norm
from omit_input import PARENT
from probe_scores import evaluate
from role_fit import ARMS,collapse,PENALTY
from role_inputs import compact,OUT,sparse,direct
from rule_scores import models
from rules import flatten,predict
from screen import TASKS,TextEmbedding
from universal import sha


def load(rec):
    job = json.loads((OUT/"role_job.json").read_text())
    reply = json.loads((OUT/"role_receipt.json").read_text())
    if (job["stats"]!=sha(OUT/"stats.npz") or job["codes"]!=sha(OUT/"codes.npz")
        or job["worker"]!=sha("m24/role_fit.py") or job["inputs"]!=json.loads((OUT/"source.json").read_text())
        or any(sha(f"m24/{k}.py")!=v for k,v in job["inputs"]["scripts"].items())
        or reply["job"]!=sha(OUT/"role_job.json") or reply["out"]!=sha(OUT/"role_out.npz")):
        raise ValueError("receipt")
    with np.load(OUT/"codes.npz") as f:
        markers,dims,values = f["markers"].tolist(),f["dims"],f["values"]
    with np.load(OUT/"role_out.npz") as f:
        matrices = {k:f[k] for k in ARMS}
    with np.load(OUT/"stats.npz") as f:
        gram,rhs = f["gram"],f["rhs"]
    errors = {}
    for k,groups in ARMS.items():
        g,b = collapse(gram,rhs,groups,128)
        v = matrices[k]
        err = float(np.linalg.norm(g@v+PENALTY*v-b)/np.linalg.norm(b))
        if not err<1.e-5:
            raise ValueError("rounding")
        errors[k] = err
    rec.update(job=job,worker=reply,script=sha(__file__),penalty=PENALTY,float32_errors=errors,usage={})
    tok,w = compact()
    enc = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(PARENT.resolve()),local_files_only=True)
    _,rules,_,old = models()
    def encode(task,texts,z):
        q = np.stack(list(enc.query_embed(texts,batch_size=64)))
        rows = [e.ids for e in tok.encode_batch_fast(texts)]
        for i,row in enumerate(rows[:64]):
            ix,c = np.unique(row,return_counts=True)
            np.testing.assert_allclose(q[i],norm(np.sqrt(c.astype("f"))@w[ix]),atol=1.e-6)
        parent = norm(q+predict(rules["correction"],*flatten([e.ids for e in old.encode_batch_fast(texts)])))
        out = dict(wp64_rules=parent)
        words = [r[1:-1] for r in rows]
        a = sparse(words,markers,dims,values)
        rec["usage"][task] = dict(affected=int((np.diff(a.indptr)>0).sum()),nnz=a.nnz,n=len(texts))
        for name,groups in ARMS.items():
            coef = matrices[name]
            b = np.tile(coef,(64//groups,1))
            delta = a@b
            for i,row in enumerate(words[:8]):
                gold = direct(row,markers,dims,values).reshape(-1,groups*128).sum(0)@coef
                np.testing.assert_allclose(gold,delta[i],atol=1.e-6)
            out[name] = norm(parent+delta)
        return out
    return encode


if __name__=="__main__":
    evaluate("u24",load,[(n,b) for n in ARMS for b in ("wp64_rules","v1")]+
             [("ordered","tied"),("tied","shared")])
    with np.load("m24/u24.npz") as new,np.load("m24/compact_rule.npz") as ref:
        for task in TASKS:
            np.testing.assert_array_equal(new[task+"_wp64_rules"],ref[task+"_wp64_rules"])
