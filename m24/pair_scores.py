"""U45. Apply a fixed offline pair correction on original singleton edges only."""
from pathlib import Path
import numpy as np
from public_encoder import PublicZero,normalized
from public_eval import evaluate,TASKS
from pair_factor import OUT,TABLE,K,sha,read,inputs,basis

ARMS = ("complete","factor","average")


class Factors:
    def __init__(self):
        job,ids,reps,nearest = inputs()
        rec = read(OUT/"fit.json")
        if (rec["script"]!=sha("m24/pair_factor.py") or rec["job"]!=job or rec["file"]!=sha(OUT/"factor.npz")
            or rec["probe"]!=read(OUT/"probe.json")):
            raise ValueError("model")
        self.rec = rec
        with np.load(OUT/"factor.npz") as f:
            for name,v in [("ids",ids),("reps",reps),("nearest",nearest)]:
                np.testing.assert_array_equal(v,f[name])
            self.means,self.grid,self.codes,self.single,self.center = [
                f[k].astype("f") for k in ("means","grid","codes","single","center")]
        self.grand = self.grid.mean((0,1),dtype="d").astype("f")
        self.pos = np.searchsorted(ids,reps)
        self.near = nearest
        self.by_id = {int(k):i for i,k in enumerate(ids)}
        self.full = []
        for i,h in enumerate(rec["probe"]["parts"]):
            p = OUT/f"effect{i}.npy"
            if sha(p)!=h:
                raise ValueError("probe")
            self.full.append(np.load(p,mmap_mode="r"))

    def edges(self,orig,cont):
        u,v,where,lengths = [],[],[],[]
        for i,bag in enumerate(orig):
            words = []
            for k in bag[1:-1]:
                if words and cont[k]:
                    words[-1] = None
                else:
                    words.append(self.by_id.get(k))
            lengths.append(max(0,len(words)-1))
            for a,b in zip(words,words[1:]):
                if a is not None and b is not None:
                    u.append(a)
                    v.append(b)
                    where.append(i)
        return tuple(np.asarray(x,"i4") for x in (u,v,where,lengths))

    def vectors(self,i,j):
        a,b = self.near[i],self.near[j]
        coarse = self.grid[a,b]
        def role(r,k,anchor):
            feat = basis(self.single,self.means,self.center,r,self.pos[anchor],k)
            value = self.means[r,k]+np.einsum("ijk,ij->ik",feat,self.codes[r,anchor,k])
            matched = k==self.pos[self.near[k]]
            value[matched] = coarse[matched]
            ref = np.empty_like(value)
            for t in np.unique(anchor):
                mask = anchor==t
                ref[mask] = self.full[r*K+t][k[mask]]
            for index in (0,len(k)-1):
                p,h = k[index],anchor[index]
                if matched[index]:
                    check = coarse[index]
                else:
                    x,y,z,w,c = self.codes[r,h,p].astype("d")
                    check = (self.means[r,p]+x*self.single[p]+y*self.single[self.pos[h]]
                             +z*self.means[r,p]+w*self.means[1-r,self.pos[h]]+c*self.center)
                np.testing.assert_allclose(value[index],check,atol=1.e-6)
            return value,ref
        left,l = role(0,i,b)
        right,r = role(1,j,a)
        complete = l+r-coarse
        for index in (0,len(i)-1):
            expected = (self.full[b[index]][i[index]].astype("d")+self.full[K+a[index]][j[index]]
                        -self.full[b[index]][self.pos[a[index]]])
            np.testing.assert_allclose(complete[index],expected,atol=1.e-7)
        return dict(complete=complete,factor=left+right-coarse,average=self.means[0,i]+self.means[1,j]-self.grand)


def load(rec):
    model = PublicZero()
    pairs = Factors()
    ref = read(Path("m24/u42_replay.json"))
    if ref["build"]!=sha(TABLE/"table.json") or ref["paired"]!=sha("m24/u42_replay.npz"):
        raise ValueError("U42")
    rec.update(script=sha(__file__),model=pairs.rec,u42=sha("m24/u42_replay.json"),coverage={})
    def encode(task,texts,z):
        orig,x,delta = model.parts(texts)
        base = normalized(x@model.w+delta)
        u,v,where,lengths = pairs.edges(orig,model.cont)
        raw = {k:np.zeros_like(base) for k in ARMS}
        for low in range(0,len(u),2048):
            s = slice(low,low+2048)
            for k,y in pairs.vectors(u[s],v[s]).items():
                np.add.at(raw[k],where[s],y)
        rec["coverage"][task] = dict(eligible=len(u),edges=int(lengths.sum()),changed=len(np.unique(where)))
        den = 2*np.sqrt(np.maximum(1,lengths).astype("f"))[:,None]
        out = dict(public=base)
        active = np.unique(where)
        for k,y in raw.items():
            q = base.copy()
            q[active] = normalized(base[active]+y[active]/den[active])
            out[k] = q
        return out
    return encode


if __name__=="__main__":
    evaluate("u45",load,[(a,b) for a in ARMS for b in ("v1","public")]+
             [("factor","complete"),("factor","average")])
    with np.load("m24/u42_replay.npz") as a,np.load("m24/u45.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(a[task+"_public"],b[task+"_public"])
