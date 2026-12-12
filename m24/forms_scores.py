"""U48. Verify additional classes jointly and individually on the same U43 parent."""
from pathlib import Path
import numpy as np
from public_encoder import PublicZero,normalized,weights,matrix
from public_eval import evaluate,TASKS
from forms import OUT,PARENT,ARMS,inputs,read,sha


class Forms:
    def __init__(self):
        self.model = PublicZero()
        job,ptr,ids,self.cat = inputs()
        self.fit = fit = read(OUT/"fit.json")
        if (fit["script"]!=sha("m24/forms_fit.py") or fit["job"]!=job or fit["model"]!=sha(OUT/"extra.safetensors")
            or fit["encoder"]!=sha("m24/public_encoder.py") or fit["compile"]!=sha("m24/public_table.py")
            or read(PARENT/"models.json")["files"]["weighted"]["sha"]!=sha(PARENT/"weighted.safetensors")):
            raise ValueError("model")
        self.w = weights(PARENT/"weighted.safetensors")
        self.extra = weights(OUT/"extra.safetensors")
        self.n = len(self.w)
        self.keys = {tuple(ids[i:j].tolist()):k for k,(i,j) in enumerate(zip(ptr,ptr[1:]))}
        if len(self.keys)!=len(self.extra) or self.keys.keys()&self.model.keys.keys():
            raise ValueError("distinct keys")

    def parse(self,row,mask):
        output = [101]
        i = 1
        hits = set()
        while i<len(row)-1:
            j = i+1
            while j<len(row)-1 and self.model.cont[row[j]]:
                j+=1
            index = self.keys.get(tuple(row[i:j]))
            if index is not None and mask[self.cat[index]]:
                output.append(self.n+index)
                hits.add(self.cat[index])
            elif (prior:=self.model.keys.get(tuple(row[i:j]))) is not None:
                output.append(prior)
            else:
                output.extend(row[i:j])
            i = j
        output.append(102)
        return output,hits

    def apply(self,rows,base,mask):
        changed = []
        seqs = []
        offsets = []
        seen = []
        for i,row in enumerate(rows):
            seq,hits = self.parse(row,mask)
            if not hits:
                continue
            changed.append(i)
            seen.append(len(hits))
            seqs.append(seq)
            leftover = [k for k in seq if k<len(self.model.cont)]
            _,missing = self.model.parse(leftover)
            offsets.append(self.model.adjust(missing))
        q = base.copy()
        active = np.zeros(len(q),bool)
        if len(changed):
            design = matrix(seqs,self.n+len(self.extra))
            raw = design[:,:self.n]@self.w+design[:,self.n:]@self.extra
            q[changed] = normalized(raw+np.stack(offsets))
            active[changed] = True
        return q,active,int(sum(k>1 for k in seen))


def load(rec):
    f = Forms()
    ref = read(Path("m24/u43.json"))
    if ref["build"]!=sha(PARENT/"models.json") or ref["paired"]!=sha("m24/u43.npz"):
        raise ValueError("parent")
    rec.update(script=sha(__file__),fit=f.fit,build=sha(OUT/"fit.json"),u43=sha("m24/u43.json"),coverage={})
    def encode(task,texts,z):
        raw = [e.ids for e in f.model.tok.encode_batch_fast(texts)]
        parsed = [f.model.parse(s) for s in raw]
        rows = [r for r,_ in parsed]
        d = np.stack([f.model.adjust(m) for _,m in parsed])
        base = normalized(matrix(rows,f.n)@f.w+d)
        out = dict(weighted=base)
        stats = rec["coverage"][task] = {}
        count = np.zeros(len(rows),int)
        for k,arm in enumerate(ARMS):
            out[arm],active,_ = f.apply(raw,base,np.arange(4)==k)
            stats[arm] = int(active.sum())
            count += active
            np.testing.assert_array_equal(base[~active],out[arm][~active])
        out["combined"],active,overlap = f.apply(raw,base,np.ones(4,bool))
        np.testing.assert_array_equal(count>0,active)
        np.testing.assert_array_equal(base[~active],out["combined"][~active])
        if overlap!=int(sum(count>1)):
            raise ValueError("coverage")
        from collections import Counter
        for i in np.flatnonzero(active)[:48]:
            r = []
            for k in raw[i][1:-1]:
                if f.model.cont[k] and r:
                    r[-1] += (k,)
                else:
                    r.append((k,))
            tokens = [101,102]
            remaining = []
            for g in r:
                if g in f.keys:
                    tokens.append(f.n+f.keys[g])
                elif g in f.model.keys:
                    tokens.append(f.model.keys[g])
                else:
                    tokens.extend(g)
                    if f.model.parse([101,*g,102])[1]:
                        remaining.append(g)
            v = sum(np.sqrt(n)*(f.w[k] if k<f.n else f.extra[k-f.n]).astype("d")
                    for k,n in Counter(tokens).items())
            v += f.model.adjust(Counter(remaining))
            np.testing.assert_allclose(out["combined"][i],normalized(v),atol=1.e-6)
        stats.update(combined=int(active.sum()),overlap=overlap)
        return out
    return encode


if __name__=="__main__":
    evaluate("u48",load,[(a,b) for a in (*ARMS,"combined") for b in ("weighted","v1")])
    with np.load("m24/u43.npz") as a,np.load("m24/u48.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(a[task+"_weighted"],b[task+"_weighted"])
