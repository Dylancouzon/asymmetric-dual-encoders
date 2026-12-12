"""Trace U53 vs U50 without exporting development inputs or altering either build."""
import numpy as np
from legacy_native import LegacyZero,HERE,sha,read
from legacy_transfer import load,Titles,inputs,weights,SIGNAL,FORMS,normalized,flatten,predict
from public_words import save
from probe_scores import TASKS,load_task
from dict_inputs import split
from collections import Counter

def main():
    ref = read(HERE/"u53.json")
    p = LegacyZero("legacy8")
    if p.info!=ref["build"] or ref["paired"]!=sha(HERE/"u53.npz") or ref["script"]!=sha(HERE/"legacy_quality.py"):
        raise ValueError("U53")
    t = Titles()
    f = t.model
    parent = load({})
    w = weights(SIGNAL/"signal_both/model.safetensors")
    new = weights(FORMS/"extra.safetensors")
    _,ptr,ids,cat = inputs()
    base = {tuple(e.ids[1:-1]) for e in f.orig.encode_batch_fast(sorted(f.known))}
    extra = {tuple(ids[a:b].tolist()):j for j,(a,b) in enumerate(zip(ptr,ptr[1:])) if cat[j]<3}
    keep = [g for g in extra if g not in t.lookup and g not in base]
    start = t.n+len(t.extra)
    idx = {g:start+i for i,g in enumerate(keep)}
    f.labels.extend(["word"]*len(keep))
    cont = [s.startswith("##") for s in f.labels]
    rec = dict(u53=sha(HERE/"u53.json"),script=sha(__file__),tasks={})
    for task in TASKS:
        texts = load_task(task)[1]
        orig = [e.ids for e in f.orig.encode_batch_fast(texts)]
        rows = [t.expand(e.ids) for e in f.tok.encode_batch_fast(texts)]
        c = predict(f.rules,*flatten(orig))
        reference = parent(task,texts,None)["extended"]
        changed = different = 0
        same_max = other_max = 0.
        for i,r in enumerate(rows):
            old = [101]
            for g in split(r,cont):
                if g in idx:
                    old.append(idx[g])
                else:
                    old.extend(g)
            old.append(102)
            y,actual = p.encode(texts[i],inspect=True)
            delta = float(np.max(np.abs(y-reference[i])))
            if old==actual:
                same_max = max(delta,same_max)
                if delta>=2.e-6:
                    raise ValueError("unexplained difference")
                continue
            changed += 1
            different += int(delta>=2.e-6)
            other_max = max(delta,other_max)
            def word(j):
                return w[j] if j<t.n else t.extra[j-t.n] if j<start else new[extra[keep[j-start]]]
            raw = sum(np.sqrt(v)*word(k).astype("d") for k,v in Counter(old).items())
            check = normalized(normalized(raw+f.adjustment(old))+c[i])
            np.testing.assert_allclose(check,reference[i],atol=2.e-6)
        a = rec["tasks"][task] = dict(n=len(rows),changed_segments=changed,changed_vectors=different,
                                       matched_max=same_max,changed_max=other_max)
        print(task,a,flush=True)
        if max(same_max,other_max)!=ref["checks"][task]["max_vs_u50"]:
            raise ValueError("different run")
    save(HERE/"u53_trace.json",rec)

if __name__=="__main__":
    main()
