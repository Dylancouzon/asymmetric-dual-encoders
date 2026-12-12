"""U49. Experimental CPU encoder for trusted local assets only. No training dependencies."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer
from public_words import N,MODELS,sha,read

OUT = Path("work/m24/native_public")
CPP = Path("m24/native_public.cpp")
LIB = OUT/"public.dylib"
FIELDS = "table weight original ow ptr piece bucket entry flags extra scale projection codes step mapping".split()


class Assets(ct.Structure):
    _fields_ = [(s,ct.c_void_p) for s in FIELDS]+[("bits",ct.c_int32)]


class NativePublic:
    def __init__(self,name):
        self.name = name
        self.info = info = read(OUT/"build.json")
        model = info["models"][name]
        bits,n = model["bits"],model["n"]
        path = OUT/(name+".npz")
        vocab = OUT/"tokenizer.json"
        if (sys.byteorder!="little" or bits not in (2,4) or not 0<n<1500000 or sha(path)!=model["sha"]
            or info["loader"]!=sha(__file__) or info["library"]!=sha(LIB) or info["cpp"]!=sha(CPP)
            or info["tokenizer"]!=sha(vocab) or info["tokenizer"]!=MODELS["tokenizer.json"]):
            raise ValueError("unverified build")
        self.tok = Tokenizer.from_file(str(vocab))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=512)
        if self.tok.get_vocab_size()!=N:
            raise ValueError("vocabulary")
        with np.load(path,allow_pickle=False) as f:
            self.arrays = a = {k:f[k] for k in FIELDS}
        ptr,pieces,bucket,entry,m = [a[k] for k in ("ptr","piece","bucket","entry","mapping")]
        support = len(a["codes"])
        shapes = [(N,1024),(N,),(N,1024),(N,),(n+1,),(len(pieces),),(65537,),(n,),(N,),
                  (n,128*bits),(n,16),(n if bits==2 else 0,),(support,1024),(support,),(2*N,)]
        types = "i1 f4 i1 f4 i4 i4 i4 i4 u2 u1 f4 f4 i1 f4 i4".split()
        for field,shape,dtype in zip(FIELDS,shapes,types,strict=True):
            v = a[field]
            if (v.shape!=shape or v.dtype!=np.dtype(dtype) or not v.flags.c_contiguous or not v.flags.aligned
                or (dtype=="f4" and not np.isfinite(v).all())):
                raise ValueError(field)
        if (ptr[0] or ptr[-1]!=len(pieces) or ptr.min()<0 or ptr.max()>len(pieces) or np.diff(ptr).min()<2
            or np.diff(ptr).max()>32 or pieces.min()<0 or pieces.max()>=N or bucket[0] or bucket[-1]!=n
            or bucket.min()<0 or bucket.max()>n or np.diff(bucket).min()<0 or entry.min()<0 or entry.max()>=n
            or not 0<support<=2*N or m.min()< -1 or m.max()>=support):
            raise ValueError("layout")
        self.assets = Assets(*[a[k].ctypes.data for k in FIELDS],bits)
        self.run = ct.CDLL(str(LIB.resolve())).encode_public
        self.run.argtypes = [ct.POINTER(Assets),ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.run.restype = ct.c_int

    def encode(self,text,inspect=False):
        ids = np.asarray(self.tok.encode(text).ids,"i4")
        out = np.empty(1024,"f")
        seg = np.empty(512,"i4") if inspect else None
        n = self.run(ct.byref(self.assets),ids.ctypes.data,len(ids),out.ctypes.data,seg.ctypes.data if inspect else None)
        if n<=0:
            raise ValueError(("encoder",n))
        return (out,seg[:n].tolist()) if inspect else out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Trusted local research build only.")
    parser.add_argument("--model",required=True)
    parser.add_argument("--query",required=True)
    args = parser.parse_args()
    print(json.dumps(NativePublic(args.model).encode(args.query).tolist(),allow_nan=False))
