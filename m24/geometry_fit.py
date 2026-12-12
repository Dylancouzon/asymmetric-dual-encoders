"""U47. One tree per fit. A leaf combines six shared vector directions."""
import sys
import time
import numpy as np
from geometry_input import TABLE,PARENT,OUT,SIZE,N,STELLA,PROMPT,sha,read,save,inputs,inventory
from public_encoder import weights,normalized

PENALTY = .01
MIN = 128
DEPTH = 8
ARMS = ("full","first","second","global")
TRI = np.triu_indices(6,1)
DIM = 20


def lexicon():
    idx,_,ptr,_ = inventory()
    t = np.load(TABLE/"isolated.npy",mmap_mode="r")
    w = weights(PARENT/"weighted.safetensors")
    length = np.linalg.norm(w,axis=1)
    w /= np.maximum(length,1.e-9)[:,None]
    pieces = np.r_[np.ones(N,"i4"),np.diff(ptr)]
    def mean(x):
        v = np.zeros(1024,"d")
        for j in range(0,len(idx),4096):
            v += x[idx[j:j+4096]].sum(0,dtype="d")
        return normalized(v).astype("f")
    return (t,w,length,pieces),(mean(t),mean(w))


def features(a,b,centers,repeat):
    ta,wa,la,na = a
    tb,wb,lb,nb = b
    x = np.stack([ta,tb,wa,wb,*[np.broadcast_to(c,ta.shape) for c in centers]],axis=1)
    gram = np.einsum("ijk,ilk->ijl",x,x)
    f = np.column_stack([gram[:,TRI[0],TRI[1]],la,lb,na,nb,repeat]).astype("f")
    if f.shape!=(len(x),DIM) or not np.isfinite(f).all():
        raise ValueError("features")
    return x,gram,f


def normal(gram,x,y):
    return np.column_stack([np.ones(len(gram)),gram.reshape(len(x),-1),np.einsum("ijk,ik->ij",x,y)])


def solve(stats):
    g = stats[...,1:37].reshape(*stats.shape[:-1],6,6)
    matrix = g+PENALTY*stats[...,0,None,None]*np.eye(6)
    rhs = stats[...,37:]
    b = np.linalg.solve(matrix,rhs[...,None])[...,0]
    return b,(b*rhs).sum(-1)


def tree(f,stats):
    cuts = [np.unique(np.quantile(col,np.arange(1,16)/16).astype("f")) for col in f.T]
    bins = np.stack([np.searchsorted(q,col,side="left") for q,col in zip(cuts,f.T)])
    model = np.zeros((2**(DEPTH+1),8),"f")
    model[:,0] = -1
    def grow(node,ids):
        part = stats[ids]
        total = part.sum(0)
        coef,score = solve(total)
        model[node,2:] = coef
        if node>=2**DEPTH or len(ids)<MIN*2:
            return
        best = None
        values = np.ascontiguousarray(part.T)
        for j,q in enumerate(cuts):
            seq = bins[j,ids]
            raw = np.stack([np.bincount(seq,weights=w,minlength=len(q)+1) for w in values],axis=1)
            prefix = np.cumsum(raw,axis=0)[:-1]
            ok = np.flatnonzero((prefix[:,0]>=MIN)&(total[0]-prefix[:,0]>=MIN))
            if not len(ok):
                continue
            v = prefix[ok]
            gain = solve(v)[1]+solve(total-v)[1]
            k = gain.argmax()
            if gain[k]>score+1.e-10:
                score,best = gain[k],(j,int(ok[k]))
        if best is not None:
            j,k = best
            model[node,:2] = j,cuts[j][k]
            left = bins[j,ids]<=k
            np.testing.assert_array_equal(left,f[ids,j]<=cuts[j][k])
            grow(2*node,ids[left])
            grow(2*node+1,ids[~left])
    grow(1,np.arange(len(f)))
    return model


def route(model,f):
    rows = np.arange(len(f))
    nodes = np.ones(len(f),"i4")
    for _ in range(DEPTH):
        j = model[nodes,0].astype("i4")
        right = f[rows,j]>model[nodes,1]
        nodes = np.where(j>=0,2*nodes+right,nodes)
    if not (model[nodes,0]==-1).all():
        raise ValueError("leaves")
    return model[nodes,2:],nodes


def check():
    rng = np.random.default_rng(20261227)
    for n in (256,1024):
        x = rng.normal(size=(n,6,16)).astype("f")
        f = rng.normal(size=(n,DIM)).astype("f")
        y = np.where(f[:,0,None]>0,x[:,3],x[:,5])
        g = np.einsum("ijk,ilk->ijl",x,x)
        stats = normal(g,x,y)
        m = tree(f,stats)
        b,nodes = route(m,f)
        if m[1,0]!=0:
            raise ValueError("split feature")
        for key in np.unique(nodes):
            sel = np.flatnonzero(nodes==key)
            a = x[sel].astype("d").transpose(0,2,1).reshape(-1,6)
            v = y[sel].astype("d").ravel()
            ref = np.linalg.lstsq(np.vstack([a,np.eye(6)*np.sqrt(PENALTY*len(sel))]),
                                  np.r_[v,np.zeros(6)],rcond=None)[0]
            np.testing.assert_allclose(b[sel[0]],ref,atol=5.e-6)
        print("validated",n,len(np.unique(nodes)),flush=True)


def train():
    check()
    start = time.monotonic()
    job,pairs = inputs()
    probe = read(OUT/"receipt.json")
    if (probe["job"]!=sha(OUT/"job.json") or probe["prefix"]!=PROMPT or probe["teacher"]!=STELLA
        or probe["agreement"]<.999 or len(probe["parts"])*8192!=len(pairs)):
        raise ValueError("provenance")
    data,centers = lexicon()
    feats,stats = [],[]
    for i,h in enumerate(probe["parts"]):
        path = OUT/f"quad{i}.npy"
        if sha(path)!=h:
            raise ValueError("shard")
        target = np.load(path)
        for start_at in range(0,len(target),1024):
            a,b = pairs[i*8192+start_at:i*8192+start_at+1024].T
            x,g,f = features([u[a] for u in data],[u[b] for u in data],centers,a==b)
            y = target[start_at:start_at+1024]-.5*(x[:,0]+x[:,1])
            feats.append(f)
            stats.append(normal(g,x,y))
        if i<2 or i%4==3:
            print("prepared",i+1,time.monotonic()-start,flush=True)
    f = np.vstack(feats)
    s = np.vstack(stats)
    rec = dict(job=job,probe=probe,script=sha(__file__),helper=sha("m24/public_encoder.py"),trees={},
               penalty=PENALTY,minimum=MIN,depth=DEPTH,numpy=np.__version__)
    models = {}
    for k,subset in zip(ARMS[:3],[slice(None),slice(SIZE),slice(SIZE,None)],strict=True):
        t = tree(f[subset],s[subset])
        models[k] = t
        rec["trees"][k] = dict(splits=int(sum(t[:,0]>=0)),rows=len(f[subset]))
        print(k,rec["trees"][k],time.monotonic()-start,flush=True)
    models["global"] = models["full"].copy()
    models["global"][1,0] = -1
    p = OUT/"geometry.npz"
    with p.open("xb") as out:
        np.savez(out,**models,centers=np.stack(centers))
    rec.update(file=sha(p),bytes=p.stat().st_size,seconds=time.monotonic()-start)
    save(OUT/"fit.json",rec)


if __name__=="__main__":
    {"check":check,"train":train}[sys.argv[1]]()
