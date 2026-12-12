"""Aggregate rank diagnostics. No raw examples or IDs written."""
from pathlib import Path
import re
import numpy as np
from dev import tasks, HOME, sha, read, TASKS
from public_words import tokenizer, save
from compare import bootstrap, SEED, DRAWS

ARMS = {"linear":["v1","lexical","lexical_plus","fallback","fallback_plus","u57","u57_plus"],
        "context":["equal"],"competition":["replay","single","joint"]}
PARENTS = {"equal":"v1","single":"v1","fallback_plus":"fallback",
           "lexical_plus":"lexical","u57_plus":"u57"}
PAIRS = {"r3":("equal","v1"),"single":("single","v1"),
         "r8":("lexical_plus","v1"),"piece":("fallback_plus","v1"),
         "word_effect":("lexical_plus","fallback_plus"),
         "competition":("lexical_plus","lexical"),
         "piece_competition":("fallback_plus","fallback"),
         "trees_competition":("u57_plus","u57")}


def cues(tok,texts):
    flags = []
    markers = set("or vs versus between either except without not instead rather".split())
    for text,e in zip(texts,tok.encode_batch_fast(texts),strict=True):
        words = re.findall(r"[^\W_]+",text.casefold())
        large = [w for w in words if len(w)>=4]
        code = any(any(c.isdigit() for c in w) and any(c.isalpha() for c in w) for w in words)
        parts = [tok.id_to_token(i).startswith("##") for i in e.ids[1:-1]]
        frag = any(a and b for a,b in zip(parts,parts[1:]))
        flags.append([len(words)<=3, bool(markers.intersection(words)), frag,
                      len(large)>len(set(large)),code,len(set(e.ids[1:-1]))>32])
    return dict(zip(("short","contrast","fragment","repeat","code","over32"),np.array(flags).T))


def count(mask):
    return int(mask.sum())


def events(hits,scores,arm,masks):
    parent = PARENTS[arm]
    v,p,a = (hits[k] for k in ("v1",parent,arm))
    diff = scores[arm]-scores["v1"]
    pdiff = scores[parent]-scores["v1"]
    r3 = scores["equal"]-scores["v1"]
    bad = diff<=-.30
    worst = diff<=-.99999999
    same = r3<=-.30
    inc = diff-pdiff
    severe = dict(n=count(bad),parent_severe=count(bad & (pdiff<=-.30)),
                  parent_mild=count(bad & (pdiff>-.30) & (pdiff<0)),
                  parent_ok=count(bad & (pdiff>=0)), r3_severe=count(bad & same),
                  r3_and_parent_ok=count(bad & same & (pdiff>=0)),
                  lost_first=count(bad & v[:,0] & ~a[:,0]),
                  complete_miss=count(bad & ~a.any(1)), worst=count(worst),
                  worst_parent_ok=count(worst & (pdiff>=0)),
                  worst_r3=count(worst & same),
                  recovered_without_words=count(bad & (scores["fallback_plus"]>=scores["v1"])) if arm=="lexical_plus" else None,
                  severe_without_words=count(bad & (scores["fallback_plus"]-scores["v1"]<=-.30)) if arm=="lexical_plus" else None,
                  cues={k:count(bad&m) for k,m in masks.items() if min(count(m),count(~m))>=5})
    return dict(loss=count(diff<0),gain=count(diff>0),severe=severe,
                severe_gain=count(diff>=.30), first_lost=count(v[:,0]&~a[:,0]),
                first_gained=count(~v[:,0]&a[:,0]),first_to_miss=count(v[:,0]&~a.any(1)),
                miss_to_first=count(~v.any(1)&a[:,0]),
                third_or_lower=count(v[:,0]&~a[:,:2].any(1)&a.any(1)),
                increment_loss=count(inc<=-.30),increment_gain=count(inc>=.30),
                increment_lost_first=count(p[:,0]&~a[:,0]),
                increment_gained_first=count(~p[:,0]&a[:,0]),
                increment_overlap_r3=count((inc<=-.30)&same))


def intervals(a):
    a = a[np.isfinite(a)]
    if len(a)<DRAWS*.95:
        return None
    return np.percentile(a,[2.5,97.5]).tolist()


def main():
    tok = tokenizer()
    meta = {k:read(Path("m27")/(k+".json")) for k in ARMS}
    paths = {k:HOME/(k+".npz") for k in ARMS}
    digests = {k:sha(p) for k,p in paths.items()}
    if any(digests[k]!=meta[k]["private"] for k in ARMS):
        raise ValueError("digest")
    packs = {k:np.load(p,allow_pickle=False) for k,p in paths.items()}
    partitions = read(Path("m24/generalize.json"))["partitions"]
    out = dict(script=sha(__file__),private=digests,seed=SEED,draws=DRAWS,tasks={})
    discount = 1/np.log2(np.arange(2,12))
    rng = np.random.default_rng(SEED)
    stats = {}
    for task,_,texts,ids,gold,ref,expected in tasks(True):
        hits,scores = {},{}
        ideal = np.array([min(10,len(g)) for g in gold])
        for k,pack in packs.items():
            report = meta[k]["tasks"][task]
            if report["ref"]!=ref or report["n"]!=len(ids):
                raise ValueError("task")
            np.testing.assert_array_equal(pack[task+"_ideal"],ideal)
            np.testing.assert_array_equal(pack[task+"_v1"],expected)
            for arm in ARMS[k]:
                f = np.unpackbits(pack[task+"_"+arm],axis=1,count=10).astype(bool)
                hits[arm] = f
                s = scores[arm] = (f@discount)/np.cumsum(discount)[ideal-1]
                np.testing.assert_allclose(s.mean(),report["ndcg"][arm],atol=1.e-12,rtol=0)
        np.testing.assert_array_equal(hits["equal"],hits["replay"])
        masks = cues(tok,texts)
        np.testing.assert_array_equal(hits["equal"][masks["over32"]],hits["v1"][masks["over32"]])
        if task in TASKS:
            part = partitions[task]
            bits = np.unpackbits(np.frombuffer(bytes.fromhex(part["bits"]),"u1"))
            word = masks["word"] = bits[:len(texts)].astype(bool)
            if word.sum()!=part["hits"] or bits[len(texts):].any():
                raise ValueError("word coverage")
            for left,right in (("lexical","fallback"),("lexical_plus","fallback_plus")):
                np.testing.assert_array_equal(hits[left][~word],hits[right][~word])
        d = np.column_stack([scores[a]-scores[b] for a,b in PAIRS.values()])
        record = out["tasks"][task] = dict(n=len(texts),events={arm:events(hits,scores,arm,masks)
                                                               for arm in PARENTS},slices={})
        for name,m in {"all":np.ones(len(ids),bool),**masks}.items():
            if name!="all" and min(count(m),count(~m))<5:
                record["slices"][name] = dict(n=count(m))
                continue
            record["slices"][name] = dict(n=count(m),delta=dict(zip(PAIRS,d[m].mean(0).tolist())) if m.any() else {},
                severe={arm:count(m & (scores[arm]-scores["v1"]<=-.30)) for arm in PARENTS})
        print(task,len(texts))
        if task not in TASKS:
            continue
        # One set of paired draws per task across every cue and outcome.
        names = ["all",*masks]
        columns = np.column_stack([np.ones(len(ids)),d])
        full = np.column_stack([columns]+[columns*m[:,None] for m in masks.values()])
        _,draws = bootstrap(task,ids,full,rng)
        stat = np.vstack([full.mean(0),draws]).reshape(DRAWS+1,len(names),-1)
        for i,key in enumerate(names):
            for kind,x in (("yes",stat[:,i]),("no",stat[:,0]-stat[:,i])):
                if x[0,0]<=0:
                    continue
                val = np.full_like(x[:,1:],np.nan)
                np.divide(x[:,1:],x[:,:1],out=val,where=x[:,:1]>1.e-12)
                stats.setdefault((key,kind),[]).append(val)
    out["four"] = {}
    for cue in names:
        both = {}
        for kind in ("yes","no"):
            a = stats.get((cue,kind),[])
            if len(a)==4:
                both[kind] = np.stack(a)
        if len(both)==2:
            both["difference"] = both["yes"]-both["no"]
        for kind,arr in both.items():
            block = out["four"].setdefault(cue,{})[kind] = {}
            means = arr.mean(0)
            loo = (arr[:,0].sum(0)-arr[:,0])/3
            for j,name in enumerate(PAIRS):
                block[name] = dict(mean=float(means[0,j]),ci=intervals(means[1:,j]),
                                   leave_one_out=[float(loo[:,j].min()),float(loo[:,j].max())])
    save(Path("m27/losses.json"),out)


if __name__=="__main__":
    main()
