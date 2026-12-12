"""U50. One-way transfer into the research branch. Never import from a public build."""
from pathlib import Path
import numpy as np
from forms_scores import Forms
from public_encoder import normalized,matrix,weights
from public_words import read,sha,N
from forms import OUT as FORMS,inputs
from title_repeat import Titles,digest
from reliable_rows import OUT as SIGNAL
from probe_scores import evaluate,TASKS
from rules import predict,flatten


def load(rec):
    parents = {k:read(Path("m24")/(k+".json")) for k in ("u41","u48","u38")}
    path = SIGNAL/"signal_both"
    if (parents["u41"]["u38"]!=sha("m24/u38.json") or parents["u48"]["build"]!=sha(FORMS/"fit.json")
        or parents["u48"]["script"]!=sha("m24/forms_scores.py") or parents["u41"]["script"]!=sha("m24/signal_titles.py")
        or digest(path)!=parents["u38"]["artifacts"]["signal_both"]
        or any(sha("m24/"+k+".npz")!=v["paired"] for k,v in parents.items())):
        raise ValueError("parents")
    rec.update(script=sha(__file__),refs={k:sha("m24/"+k+".json") for k in parents},coverage={},
               helpers={k:sha("m24/"+k+".py") for k in ("forms_scores","word_check","public_encoder","title_repeat")},
               label="Exploratory legacy combination only. Historical screening unresolved.")
    legacy = Titles()
    f = legacy.model
    stable = Forms()
    old = weights(path/"model.safetensors")
    known = {tuple(e.ids[1:-1]) for e in f.orig.encode_batch_fast(sorted(f.known))}
    keys = {g:j for g,j in stable.keys.items() if stable.cat[j]<3 and g not in known and g not in legacy.lookup}
    rec["additional"] = np.bincount(stable.cat[list(keys.values())]).tolist()
    start = legacy.n+len(legacy.extra)
    f.labels.extend(["word"]*len(stable.extra))
    def transfer(row,short):
        out = [101]
        i = 1
        while i<len(row)-1:
            j = i+1
            while j<len(row)-1 and f.labels[row[j]].startswith("##"):
                j+=1
            k = keys.get(tuple(row[i:j]))
            if k is not None and (not short or stable.cat[k]==0):
                out.append(start+k)
            else:
                out.extend(row[i:j])
            i = j
        return out+[102]
    def encode(task,texts,z):
        orig = [e.ids for e in f.orig.encode_batch_fast(texts)]
        rows = [legacy.expand(e.ids) for e in f.tok.encode_batch_fast(texts)]
        c = predict(f.rules,*flatten(orig))
        def pool(seq):
            x = matrix(seq,start+len(stable.extra))
            raw = x[:,:legacy.n]@old+x[:,legacy.n:start]@legacy.extra
            raw += x[:,start:]@stable.extra
            delta = np.stack([f.adjustment(r) for r in seq])
            return normalized(raw+delta)
        plain = pool(rows)
        out = dict(no_rules=plain,joint=normalized(plain+c))
        rec["coverage"][task] = {}
        for k,short in (("short",True),("extended",False)):
            changed,seq = [],[]
            for i,r in enumerate(rows):
                s = transfer(r,short)
                if s!=r:
                    changed.append(i)
                    seq.append(s)
            rec["coverage"][task][k] = len(changed)
            base = plain.copy()
            if changed:
                base[changed] = pool(seq)
            out[k] = normalized(base+c)
            if k=="extended":
                out["extended_no_rules"] = base
        raw = [e.ids for e in stable.model.tok.encode_batch_fast(texts)]
        parsed = [stable.model.parse(r) for r in raw]
        d = np.stack([stable.model.adjust(m) for _,m in parsed])
        parent = normalized(matrix([r for r,_ in parsed],stable.n)@stable.w+d)
        out["combined"] = stable.apply(raw,parent,np.ones(4,bool))[0]
        return out
    return encode


if __name__=="__main__":
    evaluate("u50",load,[(a,b) for a in ("short","extended","extended_no_rules") for b in ("v1","joint","combined")]+
             [("joint","no_rules"),("extended","extended_no_rules"),("extended","short"),("extended_no_rules","no_rules")])
    with np.load("m24/u50.npz") as new,np.load("m24/u41.npz") as a,np.load("m24/u48.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(new[task+"_joint"],a[task+"_signal_both_title"])
            np.testing.assert_array_equal(new[task+"_combined"],b[task+"_combined"])
