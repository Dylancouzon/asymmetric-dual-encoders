"""U37. Independent reconstruction of the title extension and transfer to a second seed."""
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from directions import norm
from probe_scores import evaluate
from rank_loss import compact_design
from screen import TextEmbedding,TASKS
from title_input import N,OUT,sha
from wide_repeat import FIRST,OUT as SECOND
from word_check import Frozen
from word_repeat import digest


def data():
    ref = json.loads(Path("m24/u37.json").read_text())
    path = OUT/"additional.npz"
    if (sha(path)!=ref["added_sha"] or sha("m24/u37.npz")!=ref["paired"]
        or sha("m24/title_scores.py")!=ref["script"] or sha("m24/u33.json")!=ref["u33"]):
        raise ValueError("U37")
    with np.load(path) as f:
        ids,ptr = f["ids"],f["ptr"]
        extra = f["embeddings"]*f["weights"][:,None]
    if len(ptr)!=N+1 or len(extra)!=N or np.diff(ptr).min()<2:
        raise ValueError("terms")
    return ids,ptr,extra


class Titles:
    def __init__(self):
        self.model = Frozen()
        self.n = len(self.model.w)
        ids,ptr,self.extra = data()
        self.lookup = {tuple(ids[a:b]):self.n+i for i,(a,b) in enumerate(zip(ptr,ptr[1:]))}
        if len(self.lookup)!=N:
            raise ValueError("mapping")
        self.model.labels.extend(["word"]*N)

    def expand(self,row):
        output = [101]
        j = 1
        while j<len(row)-1:
            end = j+1
            while end<len(row)-1 and self.model.labels[row[end]].startswith("##"):
                end += 1
            g = tuple(row[j:end])
            if g in self.lookup:
                output.append(self.lookup[g])
            else:
                output.extend(g)
            j = end
        output.append(102)
        return output

    def batch(self,texts):
        f = self.model
        _,rows,x,c,d,l = f.components(texts)
        base = compact_design(rows,self.n)
        used = np.unique(base.indices)
        compact = base[:,used]
        after = [self.expand(r) for r in rows]
        where = np.asarray([i for i,r in enumerate(after) if r!=rows[i]],"i4")
        chosen = [after[i] for i in where]
        if len(where):
            design = compact_design(chosen,self.n+N)
            remain = np.stack([f.adjustment(r) for r in chosen])
        def encode(path):
            item = load_file(path/"model.safetensors")
            w = item["embeddings"]*item["weights"][:,None]
            raw = compact@w[used]
            fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(path.resolve()),local_files_only=True)
            y = np.stack(list(fe.query_embed(texts,batch_size=64)))
            np.testing.assert_allclose(norm(raw),y,atol=1.e-6)
            parent = f.finish(y,c,d,np.linalg.norm(raw,axis=1,keepdims=True))
            if not len(where):
                return parent,parent.copy()
            result = parent.copy()
            upd = design[:,:self.n]@w+design[:,self.n:]@self.extra
            result[where] = norm(norm(upd+remain)+c[where])
            return parent,result
        return encode


def load(rec):
    m = json.loads(Path("m24/u33_repeat.json").read_text())
    first = json.loads(Path("m24/u33.json").read_text())
    paths = dict(diagonal=FIRST/"diagonal",second=SECOND/"second")
    if (m["u33"]!=sha("m24/u33.json") or m["paired"]!=sha("m24/u33_repeat.npz")
        or digest(paths["diagonal"])!=first["artifacts"]["diagonal"]
        or digest(paths["second"])!=m["artifacts"]["second"]):
        raise ValueError("parents")
    model = Titles()
    rec.update(script=sha(__file__),u37=sha("m24/u37.json"),repeat=sha("m24/u33_repeat.json"),
               deps={k:sha("m24/"+k+".py") for k in ("word_check","rank_loss","unseen_repeat")})
    def encode(task,texts,z):
        call = model.batch(texts)
        out = {}
        for name,p in paths.items():
            out[name],out[name+"_title"] = call(p)
        return out
    return encode


if __name__=="__main__":
    evaluate("u37_repeat",load,[(k+"_title",b) for k in ("diagonal","second") for b in (k,"v1")]+
             [("second_title","diagonal_title")])
    with np.load("m24/u37_repeat.npz") as new:
        for name,arms in (("u37",("diagonal","diagonal_title")),("u33_repeat",("diagonal","second"))):
            with np.load("m24/"+name+".npz") as ref:
                for task in TASKS:
                    for a in arms:
                        np.testing.assert_array_equal(new[task+"_"+a],ref[task+"_"+a])
