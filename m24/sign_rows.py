"""G16. One-bit residuals with FP16 block magnitudes. Keep the entire key set."""
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
import generalize as g
import public_eval as ev
from public_words import read,sha

ROOT = Path("m24")
TAG = "sign_rows"
CHANNELS = (("extra","scale"),("rest","residual"))


def shrink(q,s):
    if q.shape!=(len(s),256) or s.shape[1]!=16:
        raise ValueError("layout")
    bits = np.empty((len(s),128),"u1")
    step = np.empty(s.shape,"f2")
    for i in range(0,len(s),2048):
        sl = slice(i,i+2048)
        code = (q[sl,:,None]>>np.array([0,2,4,6],"u1"))&3
        level = 2*code.astype("i1")-3
        signs = level.reshape(-1,1024)>0
        magnitude = np.abs(level).reshape(-1,16,64).mean(2,dtype="f")
        bits[sl] = np.packbits(signs,axis=1,bitorder="little")
        step[sl] = magnitude*s[sl]
    if not np.isfinite(step).all() or np.any(step<0):
        raise ValueError("scale")
    return bits,step


def restore(bits,step):
    q = np.empty((len(bits),256),"u1")
    for i in range(0,len(bits),4096):
        sl = slice(i,i+4096)
        signs = np.unpackbits(bits[sl],axis=1,bitorder="little")
        q[sl] = ((1+signs.reshape(-1,256,4))*np.array([1,4,16,64],"u1")).sum(2,dtype="u1")
        lev = np.unpackbits(q[sl],axis=1,bitorder="little").reshape(-1,1024,2)
        if not np.array_equal((lev[:,:,0].astype("i1")+lev[:,:,1]*2).astype("i1")*2-3,signs.astype("i1")*2-1):
            raise ValueError("decoder")
    return q,step.astype("f")


def load(rec):
    start = time.monotonic()
    full = g.frozen()
    rec.update(source=sha(__file__),parent=sha(ROOT/"u57.json"),helper=sha(g.__file__),channels={})
    changes = {}
    for keys in CHANNELS:
        q,s = (full.arrays[k] for k in keys)
        bits,step = shrink(q,s)
        changes[keys[0]] = dict(zip(keys,restore(bits,step),strict=True))
        rec["channels"][keys[0]] = dict(saved=q.nbytes+s.nbytes-bits.nbytes-step.nbytes,
            zeros=int((step==0).sum()),packed=hashlib.sha256(bits).hexdigest(),step=hashlib.sha256(step).hexdigest())
        print(keys,rec["channels"][keys[0]],time.monotonic()-start,flush=True)
    arms = dict(full=full,lex=g.variant(full,**changes["extra"]),context=g.variant(full,**changes["rest"]),
                both=g.variant(full,**changes["extra"],**changes["rest"]))
    def encode(t,texts,_):
        if time.monotonic()-start>240:
            raise TimeoutError("G16")
        return {k:np.stack([v.encode(s) for s in texts]) for k,v in arms.items()}
    return encode


def verify():
    ev.verify(TAG)
    r = read(ROOT/(TAG+".json"))
    if r["source"]!=sha(__file__) or r["parent"]!=sha(ROOT/"u57.json") or r["helper"]!=sha(g.__file__):
        raise ValueError("code")
    with np.load(ROOT/(TAG+".npz")) as cur,np.load(ROOT/"u57.npz") as old:
        for t in ev.TASKS:
            np.testing.assert_array_equal(cur[t+"_full"],old[t+"_terms2"])
    for a in ("context","lex","both"):
        mean,low,_ = r["changes"][a+" minus full"]
        d = [v["ndcg"][a]-v["ndcg"]["full"] for v in r["tasks"].values()]
        print(a,mean>=-.001 and low>-.002 and min(d)>=-.002 and r["changes"][a+" minus v1"][0]>=.015,d)


if __name__=="__main__":
    if len(sys.argv)==1:
        ev.evaluate(TAG,load,[(a,k) for a in ("context","lex","both") for k in ("full","v1")])
    verify()
