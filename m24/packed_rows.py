"""U40. Trusted local int4 models with the original tokenizer and updated base rows."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.numpy import load_file

from local_zero import HERE,ROOT,PATHS,sha
from universal import BASE,TOK
from word_native import Model,NativeZero,pack4,LIB,vocabulary,N,OUT as PRIOR

OUT = ROOT/"packed_rows"
NAMES = ("diagonal","titles")


def read(p):
    return json.loads(p.read_text())


def buckets(ptr,ids):
    hashes = np.empty(len(ptr)-1,"i4")
    for i,(a,b) in enumerate(zip(ptr,ptr[1:])):
        h = 0
        for k in ids[a:b]:
            h = (h*131+int(k))&65535
        hashes[i] = h
    entry = np.argsort(hashes,kind="stable").astype("i4")
    bucket = np.cumsum(np.r_[0,np.bincount(hashes,minlength=65536)],dtype="i4")
    return bucket,entry


def build():
    from word_repeat import digest
    ref = read(HERE/"u33.json")
    add = read(HERE/"u37.json")
    source = ROOT/"wide/diagonal"
    extension = ROOT/"titles/additional.npz"
    verified = read(HERE/"u31.json")["build"]
    if (digest(source)!=ref["artifacts"]["diagonal"] or add["added_sha"]!=sha(extension)
        or add["u33"]!=sha(HERE/"u33.json") or verified!=read(PRIOR/"build.json")
        or verified["files"]["shared.npz"]["sha"]!=sha(PRIOR/"shared.npz")
        or verified["files"]["packed.npz"]["sha"]!=sha(PATHS["rules"]) or verified["native"]!=sha(LIB)
        or sha(BASE/"tokenizer.json")!=TOK or any(sha(HERE/k)!=v for k,v in verified["scripts"].items())):
        raise ValueError("unverified inputs")
    OUT.mkdir(exist_ok=False)
    rec = dict(script=sha(__file__),u31=sha(HERE/"u31.json"),u37=sha(HERE/"u37.json"),library=sha(LIB),
               models={},sources=verified["scripts"])
    weights = load_file(source/"model.safetensors")
    with np.load(PRIOR/"shared.npz") as f:
        data = {k:f[k] for k in f.files}
    data.update(table=weights["embeddings"][:N],weight=weights["weights"][:N])
    q,s = weights["embeddings"][N:],weights["weights"][N:]
    for name in NAMES:
        if name=="titles":
            with np.load(extension) as f:
                q,s = np.concatenate([q,f["embeddings"]]),np.concatenate([s,f["weights"]])
                data["ptr"] = np.concatenate([data["ptr"],len(data["piece"])+f["ptr"][1:]]).astype("i4")
                data["piece"] = np.concatenate([data["piece"],f["ids"]])
            data["bucket"],data["entry"] = buckets(data["ptr"],data["piece"])
        codes,scale = [],[]
        for i in range(0,len(q),4096):
            a,b = pack4(q[i:i+4096]*s[i:i+4096,None])
            codes.append(a)
            scale.append(b)
        path = OUT/(name+".npz")
        with path.open("xb") as f:
            np.savez(f,**data,extra=np.vstack(codes),scale=np.vstack(scale))
        files = {p.name:dict(sha=sha(p),bytes=p.stat().st_size)
                 for p in (path,PATHS["rules"],BASE/"tokenizer.json")}
        rec["models"][name] = dict(n=len(q),files=files,bytes=sum(v["bytes"] for v in files.values()))
        print(name,len(q),rec["models"][name]["bytes"],flush=True)
    with (OUT/"build.json").open("x") as f:
        json.dump(rec,f,indent=2)


class Packed(NativeZero):
    def __init__(self,name="titles"):
        if name not in NAMES or sys.byteorder!="little":
            raise ValueError("name or byte order")
        self.info = m = read(OUT/"build.json")
        bundle = OUT/(name+".npz")
        meta = m["models"][name]
        if (m["script"]!=sha(__file__) or m["library"]!=sha(LIB) or m["u31"]!=sha(HERE/"u31.json")
            or m["u37"]!=sha(HERE/"u37.json") or any(sha(HERE/k)!=v for k,v in m["sources"].items())
            or any(sha(p)!=meta["files"][p.name]["sha"] for p in (bundle,BASE/"tokenizer.json",PATHS["rules"]))
            or meta["files"]["tokenizer.json"]["sha"]!=TOK
            or meta["files"]["packed.npz"]["sha"]!=read(HERE/"masks.json")["packed"]):
            raise ValueError("asset hashes")
        self.tok = vocabulary()
        with np.load(bundle) as f,np.load(PATHS["rules"]) as g:
            keys = "table weight ptr piece bucket entry flags extra scale codes step mapping".split()
            self.arrays = a = [f[k] for k in keys]+[g[f"arr_{i}"] for i in range(4)]
        ext = meta["n"]
        ptr,piece,bucket,entry = a[2:6]
        support = len(a[9])
        shapes = [(N,1024),(N,),(ext+1,),(len(piece),),(65537,),(ext,),(N,),(ext,512),
                  (ext,16),(support,1024),(support,),(2*N,),(40795,),(len(a[13]),),(4096,),(len(a[15]),)]
        types = "i1 f4 i4 i4 i4 i4 u2 u1 f4 i1 f4 i4 u4 u4 u4 f4".split()
        if (not all(v.shape==shape and v.dtype==np.dtype(t) and v.flags.c_contiguous and v.flags.aligned
                    for v,shape,t in zip(a,shapes,types,strict=True))
            or ptr[0]!=0 or ptr[-1]!=len(piece) or np.diff(ptr).min()<2 or np.diff(ptr).max()>32
            or piece.min()<0 or piece.max()>=N or bucket[0]!=0 or bucket[-1]!=ext or np.diff(bucket).min()<0
            or entry.min()<0 or entry.max()>=ext or a[11].max()>=support):
            raise ValueError("layout")
        self.model = Model(*[v.ctypes.data for v in a],4)
        self.run = ct.CDLL(str(LIB)).encode_words
        self.run.argtypes = [ct.POINTER(Model),ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.run.restype = ct.c_int


if __name__=="__main__":
    args = argparse.ArgumentParser(description="Local research model. Use only with trusted assets.")
    modes = args.add_mutually_exclusive_group(required=True)
    modes.add_argument("--build",action="store_true")
    modes.add_argument("--query")
    args.add_argument("--model",choices=NAMES,default="titles")
    opts = args.parse_args()
    if opts.build:
        build()
    else:
        print(json.dumps(Packed(opts.model).encode(opts.query).tolist(),allow_nan=False))
