"""U7. Compile and validate non-neural scalar decision trees for a standard dense query."""
import ctypes as ct
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from directions import train_data,norm
from universal import ROOT,base,sha,MODEL,TOK

OUT = ROOT/"u7"
NODE = np.dtype([("test","i4"),("value","f4")])
lib = ct.CDLL(str((ROOT/"rules.dylib").resolve()))
lib.train.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]
lib.predict.argtypes = lib.train.argtypes[:-1]
lib.train.restype = lib.predict.restype = None


def flatten(bags):
    rows = [b[1:-1] for b in bags]
    p = np.cumsum([0]+list(map(len,rows)),dtype=np.int32)
    x = np.asarray([j for row in rows for j in row],dtype=np.int32)
    if len(x) and (x.min()<0 or x.max()>=30522):
        raise ValueError("token range")
    return x,p


def predict(model,x,p):
    y = np.empty((len(p)-1,1024),"f")
    lib.predict(x.ctypes.data,p.ctypes.data,len(y),model.ctypes.data,y.ctypes.data)
    return y


def interpret(model,bag):
    ids = bag[1:-1]
    features = set(ids)
    for a,b in zip(ids,ids[1:]):
        features.add(30522+((a*2654435761^b*2246822519)&8191))
    if ids:
        features.update([30522+8192+ids[0]%1024,30522+8192+1024+ids[-1]%1024])
    features.add(30522+8192+2048+min(31,len(ids)))
    out = np.zeros(1024,"f")
    for j,trees in enumerate(model):
        for tree in trees:
            i = 1
            while tree[i]["test"]>=0:
                i = 2*i+int(tree[i]["test"] in features)
            out[j]+=tree[i]["value"]
    return out


def fit(target,x,p):
    y = np.ascontiguousarray(target.T,dtype="f")
    if y.shape!=(1024,len(p)-1) or not np.isfinite(y).all():
        raise ValueError("target")
    model = np.zeros((1024,4,512),dtype=NODE)
    lib.train(x.ctypes.data,p.ctypes.data,len(p)-1,y.ctypes.data,model.ctypes.data,8)
    return model


def train():
    OUT.mkdir(exist_ok=False)
    rec = dict(script=sha(__file__),cpp=sha("m24/rules.cpp"),library=sha(ROOT/"rules.dylib"),
               tokenizer=TOK,v1=MODEL,inputs={},models={},loader=sha("m24/directions.py"),
               compiler=subprocess.check_output(["clang++","--version"],text=True).splitlines()[0])
    ids,t = train_data(rec["inputs"])
    w = base()
    z = []
    for bag in ids:
        i,c = np.unique(bag,return_counts=True)
        z.append(np.sqrt(c.astype("f"))@w[i])
    z = norm(np.stack(z))
    for name,y in [("standalone",t),("correction",t-z)]:
        x,p = flatten(ids[:512])
        start = time.monotonic()
        small = fit(y[:512],x,p)
        out = predict(small,x,p)
        for j in (0,17):
            np.testing.assert_allclose(out[j],interpret(small,ids[j]),atol=1e-6)
        print(name,"smoke 512",time.monotonic()-start,flush=True)
        x,p = flatten(ids)
        start = time.monotonic()
        model = fit(y,x,p)
        print(name,"fit",len(y),time.monotonic()-start,flush=True)
        out = predict(model,x,p)
        for j in (0,31,len(ids)-1):
            np.testing.assert_allclose(out[j],interpret(model,ids[j]),atol=1e-6)
        path = OUT/(name+".npy")
        np.save(path,model)
        rec["models"][name] = dict(sha=sha(path),bytes=path.stat().st_size,
             training_cosine=float((norm(out if name=="standalone" else z+out)*t).sum(1).mean()))
        print(rec["models"][name],flush=True)
    (OUT/"meta.json").write_text(json.dumps(rec,indent=2))


if __name__=="__main__":
    train()
