"""D9. Decompose the difference between the ideal probe and the fixed dictionary."""
import hashlib
import json
from pathlib import Path
import numpy as np

from dict_scores import parent,validated
from directions import norm
from edge_effects import OUT
from prepare import sha
from probe_scores import evaluate
from role_inputs import compact
from screen import TASKS


def load(rec):
    references = {}
    for tag in ("u26","d8"):
        path = Path("m24")/(tag+".json")
        references[tag] = json.loads(path.read_text())
        if references[tag]["paired"]!=sha(path.with_suffix(".npz")):
            raise ValueError("parent")
    if references["u26"]["script"]!=sha("m24/dict_scores.py") or references["d8"]["probe"]["script"]!=sha("m24/edge_effects.py"):
        raise ValueError("source")
    vocab,pairs,q,s = validated(rec)
    index = {w:i for i,w in enumerate(vocab)}
    keys = {tuple(k):j for j,k in enumerate(pairs)}
    inputs = parent()
    tok,w = compact()
    rec.update(label="Diagnostic only. Includes development-dependent probes. No candidate.",script=sha(__file__),
               sources={k:sha(f"m24/{k}.json") for k in references},geometry={})
    def encode(task,texts,z):
        path = OUT/(task+".npy")
        m = references["d8"]["probe"]["tasks"][task]
        if sha(path)!=m["sha"] or hashlib.sha256(b"".join(t.encode()+b"\0" for t in texts)).hexdigest()!=m["queries"]:
            raise ValueError("probe")
        all_values = np.load(path)[0]
        raw,rows = inputs(texts)
        known = np.zeros_like(raw)
        for i,row in enumerate(rows):
            ids = [index.get(g) for g in row]
            sub = [keys[e] for e in zip(ids,ids[1:]) if e in keys]
            if sub:
                known[i] = (q[sub]*s[sub,None]).sum(0)/(2*np.sqrt(len(ids)-1))
        diff = all_values-known
        span = np.zeros_like(raw)
        for i,e in enumerate(tok.encode_batch_fast(texts)):
            a = w[np.unique(e.ids)].astype("d").T
            span[i] = a@np.linalg.lstsq(a,diff[i],rcond=1.e-10)[0]
        perp = diff-span
        np.testing.assert_allclose((perp*span).sum(1),0,atol=1.e-6)
        np.testing.assert_allclose(perp+span,diff,atol=1.e-6)
        rec["geometry"][task] = float((perp*perp).sum()/(diff*diff).sum())
        return dict(wp64_rules=norm(raw),forward=norm(raw+all_values),all_pairs=norm(raw+known),
                    missing=norm(raw+diff),span=norm(raw+span),perp=norm(raw+perp))
    return encode


if __name__=="__main__":
    evaluate("d9",load,[(a,b) for a in ("missing","span","perp") for b in ("wp64_rules","v1")]+
             [("missing","forward"),("perp","span")])
    with np.load("m24/d9.npz") as new:
        for tag,k in [("d8","forward"),("u26","all_pairs"),("u26","wp64_rules")]:
            with np.load(f"m24/{tag}.npz") as ref:
                for task in TASKS:
                    np.testing.assert_array_equal(new[task+"_"+k],ref[task+"_"+k])
