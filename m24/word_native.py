"""U31. Build and run trusted local experimental CPU models from V1 and U30 assets."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer
from local_zero import HERE,ROOT,PATHS,sha
from universal import BASE,base,TOK,MODEL

OUT = ROOT/"word_native"
LIB = OUT/"words.dylib"
EXT = 168371
N = 30522


def vocabulary():
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.enable_truncation(max_length=512)
    tok.no_padding()
    return tok


def pack4(rows):
    a = rows.reshape(-1,16,64)
    step = np.maximum(np.abs(a).max(2),1.e-9)/7
    codes = (np.rint(a/step[:,:,None]).clip(-7,7)+7).astype("u1")
    b = (codes[:,:,::2]|(codes[:,:,1::2]<<4)).reshape(-1,512)
    return b,step


def build():
    ref = json.loads((HERE/"u30.json").read_text())
    old = json.loads((HERE/"u29.json").read_text())["build"]
    coef = ROOT/"unseen/ends.npz"
    if (ref["u29"]!=sha(HERE/"u29.json") or ref["models"]["ends"]["sha"]!=sha(coef)
        or any(old["inputs"][k]!=sha(p) for k,p in PATHS.items())):
        raise ValueError("source")
    base()
    OUT.mkdir(exist_ok=False)
    tok = vocabulary()
    flags = np.zeros(N,"u2")
    for k in range(N):
        name = tok.id_to_token(k)
        t = name.removeprefix("##")
        flags[k] = 256*name.startswith("##")+(len(t) if t.isascii() and t.isalpha() else 0)
    with np.load(PATHS["split"]) as f:
        ids,ptr = f["ids"],f["ptr"]
    hashes = []
    for i,j in zip(ptr,ptr[1:]):
        h = 0
        for k in ids[i:j]:
            h = (h*131+int(k))&65535
        hashes.append(h)
    entry = np.argsort(hashes,kind="stable").astype("i4")
    bucket = np.cumsum(np.r_[0,np.bincount(hashes,minlength=65536)],dtype="i4")
    with np.load(coef) as f:
        q,s = f["q"],f["s"]
    keep = np.flatnonzero((q!=0).any(1))
    mapping = np.full(2*N,-1,"i4")
    mapping[keep] = np.arange(len(keep))
    with (OUT/"shared.npz").open("xb") as f:
        np.savez(f,ptr=ptr,piece=ids,bucket=bucket,entry=entry,flags=flags,codes=q[keep],step=s[keep],mapping=mapping)
    full = load_file(PATHS["weights"])
    original = load_file(BASE/"model.safetensors")
    for k,v in original.items():
        np.testing.assert_array_equal(v,full[k][:N])
    rows,scales = full["embeddings"][N:],full["weights"][N:]
    if rows.shape!=(EXT,1024) or len(entry)!=EXT:
        raise ValueError("rows")
    with (OUT/"extra8.npz").open("xb") as f:
        np.savez(f,extra=rows,scale=scales)
    compressed,steps = [],[]
    for i in range(0,len(rows),4096):
        block = rows[i:i+4096]*scales[i:i+4096,None]
        b,scale = pack4(block)
        decoded = np.empty(block.shape,"f")
        decoded[:,::2] = (b&15).astype("f")-7
        decoded[:,1::2] = (b>>4).astype("f")-7
        if (np.abs(decoded.reshape(-1,16,64)*scale[:,:,None]-block.reshape(-1,16,64))>
                .5001*scale[:,:,None]).any():
            raise ValueError("packing")
        compressed.append(b)
        steps.append(scale)
    with (OUT/"extra4.npz").open("xb") as f:
        np.savez(f,extra=np.vstack(compressed),scale=np.vstack(steps))
    flags = ["clang++","-O3","-std=c++17","-Wall","-Wextra","-Werror","-ffp-contract=off","-dynamiclib"]
    subprocess.run(flags+[str(HERE/"word_native.cpp"),"-o",str(LIB)],check=True)
    files = {p.name:dict(sha=sha(p),bytes=p.stat().st_size)
             for p in (OUT/"extra8.npz",OUT/"extra4.npz",OUT/"shared.npz",PATHS["rules"],
                       BASE/"tokenizer.json",BASE/"model.safetensors")}
    sizes = {f"native{i}":sum(v["bytes"] for k,v in files.items() if k!=f"extra{12-i}.npz") for i in (4,8)}
    rec = dict(files=files,sizes=sizes,native=sha(LIB),flags=flags,u30=sha(HERE/"u30.json"),support=len(keep),
               scripts={k:sha(HERE/k) for k in ("word_native.cpp","word_native.py","local_zero.py","masks.cpp","universal.py")},
               compiler=subprocess.check_output(["clang++","--version"],text=True).splitlines()[0])
    with (OUT/"build.json").open("x") as f:
        json.dump(rec,f,indent=2)
    print(sizes,flush=True)


class Model(ct.Structure):
    _fields_ = [(k,ct.c_void_p) for k in ("table","weight","ptr","piece","bucket","entry","flags","extra",
                                          "scale","codes","step","mapping","offset","ranges","first","values")]+[("bits",ct.c_int32)]


class NativeZero:
    def __init__(self,bits=8):
        if bits not in (4,8) or sys.byteorder!="little":
            raise ValueError("format")
        self.info = meta = json.loads((OUT/"build.json").read_text())
        extra = OUT/f"extra{bits}.npz"
        shared = OUT/"shared.npz"
        paths = [BASE/"tokenizer.json",BASE/"model.safetensors",PATHS["rules"],shared,extra]
        if (any(sha(p)!=meta["files"][p.name]["sha"] for p in paths) or sha(LIB)!=meta["native"]
            or meta["files"]["tokenizer.json"]["sha"]!=TOK or meta["files"]["model.safetensors"]["sha"]!=MODEL
            or any(sha(HERE/k)!=v for k,v in meta["scripts"].items())
            or meta["files"]["packed.npz"]["sha"]!=json.loads((HERE/"masks.json").read_text())["packed"]):
            raise ValueError("artifact mismatch")
        self.tok = vocabulary()
        base_rows = load_file(BASE/"model.safetensors")
        with np.load(shared) as f,np.load(extra) as g,np.load(PATHS["rules"]) as h:
            self.arrays = [base_rows["embeddings"],base_rows["weights"],f["ptr"],f["piece"],f["bucket"],f["entry"],
                           f["flags"],g["extra"],g["scale"],f["codes"],f["step"],f["mapping"],*[h[f"arr_{i}"] for i in range(4)]]
        arrays = self.arrays
        ptr,piece,bucket,entry = arrays[2:6]
        support = meta["support"]
        shapes = [(N,1024),(N,),(EXT+1,),(int(ptr[-1]),),(65537,),(EXT,),(N,),(EXT,128*bits),
                  (EXT,) if bits==8 else (EXT,16),(support,1024),(support,),(2*N,),(40795,),(len(arrays[13]),),(4096,),(len(arrays[15]),)]
        types = "i1 f4 i4 i4 i4 i4 u2".split()+["i1" if bits==8 else "u1"]+" f4 i1 f4 i4 u4 u4 u4 f4".split()
        if (not all(a.shape==s and a.dtype==np.dtype(t) and a.flags.c_contiguous and a.flags.aligned
                    for a,s,t in zip(arrays,shapes,types,strict=True))
            or ptr[0]!=0 or np.diff(ptr).min()<2 or bucket[0]!=0 or bucket[-1]!=EXT or np.diff(bucket).min()<0
            or entry.min()<0 or entry.max()>=EXT or arrays[11].max()>=support):
            raise ValueError("layout")
        self.model = Model(*[a.ctypes.data for a in arrays],bits)
        self.run = ct.CDLL(str(LIB)).encode_words
        self.run.argtypes = [ct.POINTER(Model),ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.run.restype = ct.c_int

    def encode(self,text,inspect=False):
        ids = np.array(self.tok.encode(text).ids,dtype="i4")
        out = np.empty(1024,"f")
        seg = np.empty(512,"i4") if inspect else None
        n = self.run(ct.byref(self.model),ids.ctypes.data,len(ids),out.ctypes.data,seg.ctypes.data if inspect else None)
        if n<=0:
            raise ValueError(("encoder",n))
        return (out,seg[:n].tolist()) if inspect else out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Local research encoder. Trusted files only.")
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--build",action="store_true")
    op.add_argument("--query")
    parser.add_argument("--bits",type=int,choices=[4,8],default=8)
    args = parser.parse_args()
    if args.build:
        build()
    else:
        print(json.dumps(NativeZero(args.bits).encode(args.query).tolist(),allow_nan=False))
