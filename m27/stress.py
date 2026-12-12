"""Paired stress screens for confirmed, already packed models. No fitting."""
from pathlib import Path
import hashlib
import json
import re
import sys
import time

import numpy as np
import dev
import packed
from additional_score import scores as agency_scores
from additional_data import ROOT, digest

INTRO = "Hi, can someone help me with this question?\n\n"
TRAIL = "\n\nThanks in advance for your help.\nSent from my phone."
TAGS = ("transpose","join","intro","trailing","both")
TAG = "stress_more" if sys.argv[1:] == ["lean","joint"] else "stress"
PUBLIC = Path("m27")/(TAG+".json")
PRIVATE = dev.HOME/(TAG+".npz")


def edits(s):
    words = [m for m in re.finditer(r"\b[A-Za-z]{4,}\b",s)
             if m[0][-1].lower()!=m[0][-2].lower()]
    pairs = list(re.finditer(r"(?=\b([A-Za-z0-9]{2,}) ([A-Za-z0-9]{2,})\b)",s))
    if not words or not pairs:
        return None
    i = max(words,key=lambda m:len(m[0])).end()
    j = max(pairs,key=lambda m:len(m[1])+len(m[2])).end(1)
    return s[:i-2]+s[i-1]+s[i-2]+s[i:],s[:j]+s[j+1:],INTRO+s,s+TRAIL,INTRO+s+TRAIL


def cohort(task,texts,ids):
    ix = sorted(range(len(ids)),key=lambda i:hashlib.sha256((task+"\0"+str(ids[i])).encode()).digest())
    subset, inputs = [],[]
    for i in ix:
        x = edits(texts[i])
        if x is None:
            continue
        if len(set((texts[i],*x)))!=6:
            raise ValueError("unchanged edit")
        subset.append(i)
        inputs.append(x)
        if len(inputs)==512:
            break
    if not inputs:
        raise ValueError("empty cohort")
    return np.array(subset),dict(zip(TAGS,map(list,zip(*inputs)),strict=True))


def intervals(values,draws,keys):
    low,high = np.percentile(draws,[2.5,97.5],axis=0)
    return {k:[float(values[i]),float(low[i]),float(high[i])] for i,k in enumerate(keys)}


def topics(labels,delta,rng):
    group = np.unique(labels,return_inverse=True)[1]
    size = np.bincount(group)
    total = np.zeros((len(size),delta.shape[1]))
    np.add.at(total,group,delta)
    picks = rng.integers(len(size),size=(dev.DRAWS,len(size)))
    return len(size),total[picks].sum(1)/size[picks].sum(1)[:,None]


def main(arms):
    start = time.monotonic()
    if not arms or len(set(arms))!=len(arms) or not set(arms)<=set(("codes","lite","hybrid","add","joint","plus","lean")):
        raise ValueError("confirm explicit unique arm names")
    if PUBLIC.exists() or PRIVATE.exists():
        raise FileExistsError("stress")
    if not Path(dev.fastembed.__file__).resolve().is_relative_to((dev.HOME/"fastembed-main").resolve()):
        raise ValueError("FastEmbed import")
    assert edits("abcd efgh ijkl")[:2]==("abdc efgh ijkl","abcdefgh ijkl")
    assert edits("AABB xy") is None
    models = dict(v1=dev.control(False))
    models.update({arm:packed.Query(arm) for arm in arms})
    rec = dict(label="Exploratory exact development. Pointwise paired intervals.",
               tags=arms,draws=dev.DRAWS,seed=dev.SEED,conditions={},macro={})
    private = dict(sources=np.array([dev.sha(name) for name in
                    (__file__,"m27/packed.py","m27/dev.py","m24/compare.py","m27/additional_score.py")]))
    pooled = {}

    def score(task,tag,texts,docs,gold,expected=None,agency=False):
        results = {}
        for name,obj in models.items():
            x = np.stack(list(obj.query_embed(texts,batch_size=64) if name=="v1" else obj.query_embed(texts)))
            if x.dtype!=np.float32 or x.shape!=(len(texts),1024) or not np.isfinite(x).all():
                raise ValueError("vector format")
            np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=1.e-5)
            key = task+"_"+tag+"_"+name
            private[key+"_hash"] = np.array(hashlib.sha256(x.tobytes()).hexdigest())
            if agency:
                y = agency_scores(x,docs)
                if name=="v1":
                    np.testing.assert_array_equal(x,expected["v1"])
                    np.testing.assert_array_equal(y,expected["score_v1"])
            else:
                hits,y = dev.exact(x,docs,gold)
                flags = np.packbits(hits,axis=1)
                private[key+"_flags"] = flags
                if name=="v1" and expected is not None:
                    np.testing.assert_array_equal(flags,expected)
            private[key] = results[name] = y
        return results

    def report(task,tag,ids,results,clean=None):
        diffs = {arm+" minus v1":results[arm]-results["v1"] for arm in arms}
        if clean is not None:
            for arm in models:
                diffs[arm+" edit minus clean"] = results[arm]-clean[arm]
            for arm in arms:
                d = diffs[arm+" minus v1"]-(clean[arm]-clean["v1"])
                np.testing.assert_allclose(d,diffs[arm+" edit minus clean"]-diffs["v1 edit minus clean"],atol=1.e-12)
                diffs[arm+" relative robustness"] = d
        delta = np.column_stack(list(diffs.values()))
        seed = [dev.SEED,int.from_bytes(hashlib.sha256(task.encode()).digest()[:4],"big"),int(clean is not None)]
        rng = np.random.default_rng(seed)
        if tag=="agency":
            n,boot = topics(ids,delta,rng)
        else:
            n,boot = dev.bootstrap(task,ids,delta,rng)
        means = delta.mean(0)
        pooled.setdefault(tag,[]).append((task,means,boot,list(diffs)))
        row = dict(n=len(ids),groups=n,ndcg={k:float(v.mean()) for k,v in results.items()},
                   changes=intervals(means,boot,list(diffs)),
                   wins_losses={k:[int((v>0).sum()),int((v<0).sum())] for k,v in diffs.items()})
        rec["conditions"].setdefault(tag,{})[task] = row
        print(task,tag,len(ids),means[:len(arms)].round(6),round(time.monotonic()-start,2))

    for task,d,texts,ids,gold,ref,expected in dev.tasks(True):
        tag = "original" if task in dev.TASKS else "long"
        base = score(task,tag,texts,d,gold,expected)
        report(task,tag,ids,base)
        if tag=="original":
            ix,panels = cohort(task,texts,ids)
            private[task+"_cohort"] = ix
            subset = {k:v[ix] for k,v in base.items()}
            matched = [ids[i] for i in ix]
            report(task,"matched",matched,subset)
            for kind,queries in panels.items():
                altered = score(task,kind,queries,d,[gold[i] for i in ix])
                report(task,kind,matched,altered,subset)

    for task in ("irs","cfpb"):
        src = ROOT/(task+".json")
        docs = ROOT/(task+".npy")
        prior = ROOT/(task+".private.npz")
        ident = json.loads((ROOT/(task+".identities")).read_text())
        stamp = json.loads((ROOT/(task+".stamp")).read_text())
        if (ident["stamp"]!=stamp or ident["pin"]!=dev.PIN or ident["outputs"]!=digest(prior)
                or stamp["inputs"]!=digest(src) or stamp["vectors"]!=digest(docs)):
            raise ValueError(task)
        rows = json.loads(src.read_text())
        groups = [r["topic"] for r in rows]
        assert len(rows)>=80 and len(set(groups))>=8
        private[task+"_source"] = np.array(digest(src))
        with np.load(prior) as p:
            res = score(task,"agency",[r["q"] for r in rows],np.load(docs),None,p,True)
        report(task,"agency",groups,res)

    for tag,entries in pooled.items():
        names,means,boots,keys = zip(*entries)
        assert len(entries)==(2 if tag in ("long","agency") else 4)
        assert all(k==keys[0] for k in keys)
        rec["macro"][tag] = dict(changes=intervals(np.mean(means,0),np.mean(boots,0),keys[0]),
            worst={k:[names[np.argmin(col)],float(min(col))] for k,col in zip(keys[0],np.array(means).T)})
    with PRIVATE.open("xb") as f:
        np.savez_compressed(f,**private)
    dev.save(PUBLIC,rec)
    print("elapsed",time.monotonic()-start)


if __name__=="__main__":
    main(sys.argv[1:])
