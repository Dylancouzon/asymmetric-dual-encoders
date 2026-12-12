"""G12. Learn to recover missing directions from overlapping characters."""
import hashlib
from pathlib import Path
import time
import sys
import numpy as np
from scipy.sparse import csr_matrix
import generalize as g
import public_eval as ev
from public_words import N,inventory,sha,read
from public_encoder import normalized
from public_table import solve,quant
import trim_rc

ROOT = Path("m24")
TAG = "prefix_fit"


def grams(w):
    x = [26]+[ord(c)-97 for c in w]+[26]
    return [(a*27+b)*27+c for a,b,c in zip(x,x[1:],x[2:])]


def matrix(words):
    rows = [grams(w) for w in words]
    n = np.array(list(map(len,rows)))
    x = csr_matrix((np.repeat(1/np.sqrt(n.astype("f")),n),np.concatenate(rows),np.r_[0,n.cumsum()]),
                   shape=(len(words),27**3))
    x.sum_duplicates()
    return x


def learn(full,shared,rec,start):
    _,_,ptr,ids = inventory()
    words = full.tok.decode_batch([ids[i:j].tolist() for i,j in zip(ptr,ptr[1:])])
    training,test = [],[]
    for w in words:
        if len(w)<4 or not w.isalpha() or not w.isascii() or not w.islower():
            raise ValueError("word")
        if int.from_bytes(hashlib.sha256(w[:4].encode()).digest(),"big")%5:
            if len(training)<65536:
                training.append(w)
        elif len(test)<16384:
            test.append(w)
        if (len(training),len(test))==(65536,16384):
            break
    if set(w[:4] for w in training)&set(w[:4] for w in test) or (len(training),len(test))!=(65536,16384):
        raise ValueError("split")
    def encode(words):
        target,base = [],[]
        for i,w in enumerate(words):
            x,units,*_ = full.encode(w,True)
            if len(units)!=3 or units[1]<N:
                raise ValueError("missing training row")
            target.append(x)
            base.append(shared.encode(w))
            if i in (31,511) or (i+1)%16384==0:
                print("words",i+1,round(time.monotonic()-start,2),flush=True)
        return np.stack(target),np.stack(base)
    target,base = encode(training)
    x = matrix(training)
    support = np.unique(x.indices)
    beta,info = solve(x[:,support],target-base)
    q,s = quant(beta)
    b = np.zeros((27**3,1024),"f")
    b[support] = q*s[:,None]
    h = lambda t:hashlib.sha256("\n".join(t).encode()).hexdigest()
    target,base = encode(test)
    pred = normalized(base+matrix(test)@b)
    def err(x):
        return float(np.sum((target-x)**2,axis=1).astype("d").mean())
    rec.update(train=h(training),test=h(test),support=len(support),solver=info,
               codes=hashlib.sha256(q.tobytes()+s.tobytes()).hexdigest(),before=err(base),after=err(pred))
    print("held",rec["before"],rec["after"],time.monotonic()-start,flush=True)
    return b


def correction(model,b):
    labels = [model.tok.id_to_token(i).removeprefix("##") for i in range(N)]
    cont = (model.arrays["flags"]&256!=0).tolist()
    def one(s):
        v,seg,*_ = model.encode(s,True)
        keys = set(seg[1:-1])
        seen = set()
        delta = np.zeros(1024,"f")
        i = 1
        while i<len(seg)-1:
            j = i+1
            while j<len(seg)-1 and seg[j]<N and cont[seg[j]]:
                j+=1
            if j-i>1 and seg[i]<N:
                w = "".join(labels[k] for k in seg[i:j])
                if w not in seen and w.isascii() and w.isalpha() and w.islower() and 4<=len(w)<=32:
                    seen.add(w)
                    delta+=b[grams(w)].sum(0)/np.sqrt(np.float32(len(w)))
            i = j
        return v,normalized(v+delta/np.sqrt(np.float32(len(keys)))) if seen else v,bool(seen)
    return one


def load(rec):
    start = time.monotonic()
    full = g.frozen()
    shared = g.variant(full,True)
    path = trim_rc.OUT/"trim160"
    ref = read(ROOT/"trim_rc.json")
    if sha(trim_rc.__file__)!=ref["script"] or read(path/"build.json")!=ref["packages"]["trim160"]:
        raise ValueError("trim")
    trim = trim_rc.TrimTerms(path)
    rec.update(source=sha(__file__),helpers={k:sha(ROOT/(k+".py")) for k in ("public_table","generalize","trim_rc")},
               u57=sha(ROOT/"u57.json"),trim=sha(ROOT/"trim_rc.json"),cases={})
    b = learn(full,shared,rec,start)
    arms = {k:correction(m,b) for k,m in dict(full=full,shared=shared,trim160=trim).items()}
    def encode(t,texts,_):
        out = {}
        rec["cases"][t] = {}
        for k,one in arms.items():
            x,y,mask = zip(*(one(s) for s in texts))
            out[k],out[k+"_pred"] = np.stack(x),np.stack(y)
            rec["cases"][t][k] = sum(mask)
            if time.monotonic()-start>300:
                raise TimeoutError("G12")
        return out
    return encode


if __name__=="__main__":
    if len(sys.argv)==1:
        ev.evaluate(TAG,load,[(k+"_pred",k) for k in ("full","shared","trim160")]+
                    [(k+"_pred","v1") for k in ("full","shared","trim160")])
    ev.verify(TAG)
    with np.load(ROOT/(TAG+".npz")) as cur:
        for k,old in (("full","generalize"),("shared","generalize"),("trim160","trim_rc")):
            with np.load(ROOT/(old+".npz")) as ref:
                for t in ev.TASKS:
                    np.testing.assert_array_equal(cur[t+"_"+k],ref[t+"_"+k])
