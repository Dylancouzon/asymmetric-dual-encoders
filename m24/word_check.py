"""U31. Cross-check packed lookup, grouping and arithmetic versus explicit Python."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from safetensors.numpy import load_file

from dict_inputs import split
from directions import norm
from local_zero import PATHS,ROOT,sha
from probe_scores import evaluate
from rank_loss import compact_design
from rule_scores import models
from rules import predict,flatten
from screen import TextEmbedding,TASKS
from unseen import UNION
from unseen_repeat import sum_rows,terms
from word_native import NativeZero,N
from word_repeat import digest


class Frozen:
    def __init__(self):
        rec = json.loads(Path("m24/u30.json").read_text())
        if (rec["paired"]!=sha("m24/u30.npz") or rec["models"]["ends"]["sha"]!=sha(ROOT/"unseen/ends.npz")
            or digest(UNION)!=json.loads(Path("m24/u16.json").read_text())["bundles"]["union"]["files"]):
            raise ValueError("reference")
        with np.load(ROOT/"unseen/ends.npz") as f:
            self.beta = f["q"]*f["s"][:,None]
        self.tok = Tokenizer.from_file(str(PATHS["tokenizer"]))
        self.tok.enable_truncation(max_length=512)
        self.tok.no_padding()
        self.enc = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(UNION.resolve()),local_files_only=True)
        _,trees,_,self.orig = models()
        self.rules = trees["correction"]
        t = load_file(PATHS["weights"])
        self.w = t["embeddings"]*t["weights"][:,None]
        self.labels = [self.tok.id_to_token(i) for i in range(len(self.w))]
        self.known = set(self.labels[N:])

    def adjustment(self,ids):
        v = np.zeros(1024,"f")
        groups,_ = terms(ids,self.labels,self.known)
        for g,h in groups.items():
            a = sum_rows(g,self.w)
            mag = np.sqrt(h)*np.linalg.norm(a+self.w[101]+self.w[102])
            v += mag*(self.beta[list(g)].mean(0)+.5*(self.beta[N+g[0]]-self.beta[N+g[-1]]))
        return v

    def components(self,texts):
        orig = [e.ids for e in self.orig.encode_batch_fast(texts)]
        rows = [e.ids for e in self.tok.encode_batch_fast(texts)]
        c = predict(self.rules,*flatten(orig))
        x = np.stack(list(self.enc.query_embed(texts,batch_size=64)))
        raw = compact_design(rows,len(self.w))@self.w
        length = np.linalg.norm(raw,axis=1,keepdims=True)
        np.testing.assert_allclose(x,raw/length,atol=1.e-6)
        delta = np.stack([self.adjustment(row) for row in rows])
        return orig,rows,x,c,delta,length

    @staticmethod
    def finish(x,c,delta,length):
        use = (delta!=0).any(1)
        y = x.copy()
        y[use] = norm(x[use]+delta[use]/length[use])
        return norm(y+c)


def load(rec):
    frozen = Frozen()
    native = {k:NativeZero(k) for k in (4,8)}
    rec.update(script=sha(__file__),parent=sha("m24/u30.json"),build=native[8].info,tests={},
               helpers={k:sha(f"m24/{k}.py") for k in ("unseen_repeat","dict_inputs","rank_loss")})
    cont = [k.startswith("##") for k in frozen.labels[:N]]
    def explicit(ids):
        new = [101]
        for g in split(ids,cont):
            key = "".join(frozen.labels[k].removeprefix("##") for k in g)
            if len(g)>1 and key in frozen.known:
                new.append(frozen.tok.token_to_id(key))
            else:
                new.extend(g)
        return new+[102]
    def dequant(k,ids):
        total = np.zeros(1024,"d")
        for j,n in Counter(ids).items():
            if j<N or k==8:
                v = frozen.w[j].astype("d")
            else:
                y = frozen.w[j].reshape(-1,64)
                step = np.maximum(np.abs(y).max(1),1.e-9)/7
                v = (np.rint(y/step[:,None])*step[:,None]).ravel()
            total += np.sqrt(n)*v
        return total
    def encode(task,texts,z):
        orig,rows,x,c,d,l = frozen.components(texts)
        out = dict(ends=frozen.finish(x,c,d,l),union_rules=norm(x+c))
        stats = rec["tests"][task] = {}
        for k,enc in native.items():
            v = np.empty_like(x)
            changes,checks = 0,0
            for i,text in enumerate(texts):
                v[i],ids = enc.encode(text,inspect=True)
                if ids!=explicit(orig[i]):
                    raise ValueError("segmentation")
                changes+=int(rows[i]!=ids)
                if i<64 or i%79==0 or rows[i]!=ids or task=="synthetic":
                    checks+=1
                    a = norm(norm(dequant(k,ids)+frozen.adjustment(ids))+c[i])
                    np.testing.assert_allclose(v[i],a,atol=2.e-6)
            stats[str(k)] = dict(n=len(texts),changes=changes,verified=checks,
                         max_difference=float(np.linalg.norm(v-out["ends"],axis=1).max()))
            out[f"native{k}"] = v
        print(task,stats,flush=True)
        return out
    cases = ["","   ","[UNK] [SEP] [CLS]","非 ASCII","naïve","a"*512,"x "*600,"123456","😀"]
    for k in np.linspace(N,len(frozen.w)-1,32,dtype=int):
        s = frozen.labels[k]
        cases.extend([s.upper(),s+" "+s,"_"+s+"_"," ".join([s]*512),"qzzqxqzzx qzzqxqzzx "+s])
    encode("synthetic",cases,None)
    return encode


if __name__=="__main__":
    evaluate("u31",load,[(a,b) for a in ("native4","native8") for b in ("ends","union_rules","v1")]+
             [("native4","native8")])
    with np.load("m24/u31.npz") as new,np.load("m24/u30.npz") as ref:
        for task in TASKS:
            for k in ("ends","union_rules"):
                np.testing.assert_array_equal(new[task+"_"+k],ref[task+"_"+k])
