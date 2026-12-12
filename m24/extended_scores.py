"""U51 and U52. Hold U43 and the extra term selection fixed across comparisons."""
from pathlib import Path
import sys
import numpy as np
from forms_scores import Forms
from forms_context import OUT as CONTEXT,ARMS,NEW
from forms import OUT as FORMS
from public_encoder import normalized,matrix,weights
from public_words import sha,read
from public_eval import evaluate,TASKS
import tail_forms


def load(rec,tag):
    model = Forms()
    ref = read(Path("m24/u48.json"))
    if ref["script"]!=sha("m24/forms_scores.py") or ref["paired"]!=sha("m24/u48.npz") or ref["fit"]!=model.fit:
        raise ValueError("U48")
    if tag=="u51":
        m = read(CONTEXT/"fit.json")
        if (m["script"]!=sha("m24/forms_context.py") or m["job"]["parent"]!=sha(FORMS/"fit.json")
            or any(sha(CONTEXT/(k+".safetensors"))!=m["files"][k] for k in ARMS)):
            raise ValueError("context")
    elif tag=="u52":
        m = read(tail_forms.OUT/"fit.json")
        job,ptr,ids,cat = tail_forms.inputs()
        if (job!=m["job"] or m["model"]!=sha(tail_forms.OUT/"extra.safetensors")
            or m["script"]!=sha("m24/forms_fit.py")):
            raise ValueError("tail")
        # Drop unused generated derivatives before adding the title tail.
        suffix = {tuple(ids[a:b].tolist()):NEW+j for j,(a,b) in enumerate(zip(ptr,ptr[1:]))}
        known = {k:v for k,v in model.keys.items() if v<NEW}
        if suffix.keys()&known.keys() or suffix.keys()&model.model.keys.keys():
            raise ValueError("collisions")
        added = weights(tail_forms.OUT/"extra.safetensors")
        combined = np.concatenate([model.extra[:NEW],added])
        del added
    else:
        raise ValueError(tag)
    rec.update(script=sha(__file__),u48=sha("m24/u48.json"),fit=m,coverage={})
    def encode(task,texts,z):
        raw = [e.ids for e in model.model.tok.encode_batch_fast(texts)]
        parsed = [model.model.parse(r) for r in raw]
        d = np.stack([model.model.adjust(m) for _,m in parsed])
        base = normalized(matrix([r for r,_ in parsed],model.n)@model.w+d)
        out = {"weighted":base}
        coverage = rec["coverage"][task] = {}
        def add(k,mask):
            out[k],seen,_ = model.apply(raw,base,np.array(mask,bool))
            coverage[k] = int(seen.sum())
        add("combined",[1]*4)
        add("trim",[1,1,1,0])
        initial = model.extra,model.cat,model.keys
        try:
            if tag=="u51":
                for k in ARMS:
                    model.extra = weights(CONTEXT/(k+".safetensors"))
                    add(k,[1,1,1,0])
                    if coverage[k]!=coverage["trim"]:
                        raise ValueError("coverage")
            else:
                model.keys = {**known,**suffix}
                model.extra = combined
                model.cat = np.r_[model.cat[:NEW],cat+3]
                for j,k in enumerate(tail_forms.NAMES):
                    add(k,np.arange(6)<=3+j)
        finally:
            model.extra,model.cat,model.keys = initial
        return out
    return encode


if __name__=="__main__":
    tag = sys.argv[1]
    keys = ARMS if tag=="u51" else tail_forms.NAMES
    evaluate(tag,lambda rec:load(rec,tag),[(a,b) for a in keys for b in ("trim","v1")]+
        [("trim","v1"),("trim","combined"),(keys[-1],"combined")])
    with np.load("m24/u48.npz") as a,np.load("m24/"+tag+".npz") as b:
        for task in TASKS:
            for k in ("weighted","combined"):
                np.testing.assert_array_equal(a[task+"_"+k],b[task+"_"+k])
