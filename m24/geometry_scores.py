"""U47. Evaluate a single tree over two words. No storage or fitting by query pair."""
from collections import Counter
from pathlib import Path
import numpy as np
from public_eval import evaluate,TASKS
from public_encoder import PublicZero,weights,normalized
from geometry_fit import OUT,ARMS,PARENT,TABLE,N,features,route,read,sha


class Geometry:
    def __init__(self):
        self.model = PublicZero()
        self.w = weights(PARENT/"weighted.safetensors")
        self.t = np.load(TABLE/"isolated.npy",mmap_mode="r")
        self.meta = m = read(OUT/"fit.json")
        if (m["job"]["models"]!=sha(PARENT/"models.json") or m["job"]["table"]!=sha(TABLE/"table.json")
            or m["script"]!=sha("m24/geometry_fit.py") or m["helper"]!=sha("m24/public_encoder.py")
            or m["file"]!=sha(OUT/"geometry.npz") or m["job"]["script"]!=sha("m24/geometry_input.py")
            or read(PARENT/"models.json")["files"]["weighted"]["sha"]!=sha(PARENT/"weighted.safetensors")
            or read(TABLE/"table.json")["probe"]["out"]!=sha(TABLE/"isolated.npy")):
            raise ValueError("files")
        with np.load(OUT/"geometry.npz") as f:
            self.trees = {k:f[k] for k in ARMS}
            self.centers = f["centers"]

    def term(self,g):
        k = g[0] if len(g)==1 else self.model.keys.get(g)
        if k is not None:
            t,w = self.t[k],self.w[k]
        else:
            def raw(rows):
                return sum(np.sqrt(np.float32(c))*rows[j] for j,c in Counter(g).items())
            _,missing = self.model.parse([101,*g,102])
            d = self.model.adjust(missing)
            length = np.linalg.norm(raw(self.model.w)+self.model.w[101]+self.model.w[102])
            t = normalized(self.t[list(g)].mean(0)+2*d/max(length,1.e-9))
            w = raw(self.w)+d
        return t,normalized(w),np.linalg.norm(w),len(g)

    def parse(self,orig):
        terms = {}
        a,b,q,n = [],[],[],[]
        for i,seq in enumerate(orig):
            groups = []
            for k in seq[1:-1]:
                if groups and self.model.cont[k]:
                    groups[-1] += (k,)
                else:
                    groups.append((k,))
            ids = [terms.setdefault(g,len(terms)) for g in groups]
            n.append(max(0,len(ids)-1))
            q.extend([i]*n[-1])
            a.extend(ids[:-1])
            b.extend(ids[1:])
        vectors = tuple(np.asarray(v) for v in zip(*(self.term(g) for g in terms)))
        return vectors,*[np.array(v,"i4") for v in (a,b,q,n)]

    def encode(self,task,texts,z):
        orig,u,d = self.model.parts(texts)
        base = normalized(u@self.w+d)
        data,a,b,who,count = self.parse(orig)
        out = dict(weighted=base)
        raw = {k:np.zeros_like(base) for k in ARMS}
        for i in range(0,len(a),1024):
            s = slice(i,i+1024)
            x,_,f = features([v[a[s]] for v in data],[v[b[s]] for v in data],self.centers,a[s]==b[s])
            for k,t in self.trees.items():
                c,_ = route(t,f)
                y = np.einsum("ij,ijk->ik",c,x)
                for j in (0,len(y)-1):
                    p = 1
                    while t[p,0]>=0:
                        p = 2*p+int(f[j,int(t[p,0])]>t[p,1])
                    np.testing.assert_allclose(y[j],t[p,2:].astype("d")@x[j],atol=1.e-6)
                np.add.at(raw[k],who[s],y)
        use = count>0
        for k,v in raw.items():
            q = base.copy()
            q[use] = normalized(base[use]+v[use]/(2*np.sqrt(count[use,None].astype("f"))))
            out[k] = q
        return out


def load(rec):
    model = Geometry()
    ref = read(Path("m24/u43.json"))
    if ref["paired"]!=sha("m24/u43.npz") or ref["build"]!=sha(PARENT/"models.json"):
        raise ValueError("reference")
    rec.update(script=sha(__file__),fit=model.meta,u43=sha("m24/u43.json"))
    return model.encode


if __name__=="__main__":
    evaluate("u47",load,[(a,b) for a in ARMS for b in ("weighted","v1")]+[("full","global")])
    with np.load("m24/u43.npz") as a,np.load("m24/u47.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(a[task+"_weighted"],b[task+"_weighted"])
