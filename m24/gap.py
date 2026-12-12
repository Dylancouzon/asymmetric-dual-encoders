"""D7. Describe the residual gap against Stella, without accessing candidate text or fitting."""
import json
from pathlib import Path
import re
import numpy as np
from tokenizers import Tokenizer

from blocks import tokenize
from forums import forum,FORUMS
from prepare import ROOT,dataset,sha
from word_repeat import digest


def measure():
    data = {}
    rec = dict(script=sha(__file__),status="Exploratory development score decomposition",tasks={},parents={})
    for name,field in [("compact_rule","paired"),("teacher_check","scores"),("u1_source","paired_sha256"),
                       ("u1_forums","paired_sha256")]:
        p = Path(f"m24/{name}.json")
        data[name] = json.loads(p.read_text())
        rec["parents"][name] = sha(p)
        if sha(p.with_suffix(".npz"))!=data[name][field]:
            raise ValueError("hit digest")
    wp = ROOT/"words/wp64"
    if digest(wp)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]:
        raise ValueError("model")
    full = Tokenizer.from_file(str(wp/"tokenizer.json"))
    full.enable_truncation(max_length=512)
    full.no_padding()
    base = tokenize()
    discount = 1/np.log2(2+np.arange(10))
    for task in ("squad","esci",*FORUMS):
        _,q,ids,gold,note = (forum if task in FORUMS else dataset)(task)
        b = "u1_forums" if task in FORUMS else "u1_source"
        if not (data["compact_rule"]["tasks"][task]["ref"]==data["teacher_check"]["tasks"][task]["v1_ref"]==rec["parents"][b]):
            raise ValueError("alignment")
        with np.load("m24/"+b+".npz") as ref:
            np.testing.assert_array_equal(ref[task+"_qids"],ids)
            ideal = ref[task+"_ideal_count"]
            np.testing.assert_array_equal(ideal,[min(10,len(g)) for g in gold])
        def scores(parent,name):
            with np.load("m24/"+parent+".npz") as f:
                return np.unpackbits(f[task+"_"+name],axis=1)[:,:10]@discount/discount.cumsum()[ideal-1]
        v = scores(b,"v1")
        t = scores("teacher_check","stella")
        w = scores("compact_rule","wp64_rules")
        np.testing.assert_allclose([v.mean(),w.mean(),t.mean()],
            [data["teacher_check"]["tasks"][task]["v1"],data["compact_rule"]["tasks"][task]["ndcg"]["wp64_rules"],
             data["teacher_check"]["tasks"][task]["stella"]],atol=1.e-12,rtol=0)
        seqs = base.encode_batch_fast(q)
        compact = full.encode_batch_fast(q)
        n = np.asarray([len(e.ids)-2 for e in seqs])
        def broken(rows,tokenizer):
            flags = np.asarray([tokenizer.id_to_token(i).startswith("##") for i in range(tokenizer.get_vocab_size())])
            result = np.asarray([flags[e.ids].any() for e in rows])
            slow = tokenizer.encode_batch(q)
            if any(s.ids!=f.ids or not s.tokens for s,f in zip(slow,rows,strict=True)):
                raise ValueError("tokenization")
            np.testing.assert_array_equal(result,[any(s.startswith("##") for s in e.tokens) for e in slow])
            return result
        orig,frag = broken(seqs,base),broken(compact,full)
        masks = dict(all=n>=0,short=n<=5,medium=(n>5)&(n<=10),long=n>10,
            intact=~orig&~frag,repaired=orig&~frag,fragmented=frag,
            digits_or_case=np.array([bool(re.search(r"\d|[a-z][A-Z]",s)) for s in q]),
            missed=w==0,found=w>0,both=(w>0)&(t>0),teacher_only=(w==0)&(t>0),
            compact_only=(w>0)&(t==0),neither=(w==0)&(t==0))
        out = {}
        for k,mask in masks.items():
            out[k] = dict(n=int(mask.sum()),share=float(mask.mean()),gain=float((w-v)[mask].sum()/len(q)),
                          gap=float((t-w)[mask].sum()/len(q)),positive=float(np.maximum(t-w,0)[mask].sum()/len(q)),
                          lost=float(np.minimum(t-w,0)[mask].sum()/len(q)))
        for groups in [("intact","repaired","fragmented"),("short","medium","long"),
                       ("both","teacher_only","compact_only","neither")]:
            np.testing.assert_array_equal(sum(masks[k].astype(int) for k in groups),np.ones(len(q)))
        rec["tasks"][task] = out
    rec["mean"] = {k:{f:float(np.mean([v[k][f] for v in rec["tasks"].values()]))
                       for f in ("share","gain","gap","positive","lost")} for k in masks}
    with open("m24/gap.json","x") as f:
        json.dump(rec,f,indent=2)
    for k,values in rec["mean"].items():
        print(k,*(round(v,5) for v in values.values()))


if __name__=="__main__":
    measure()
