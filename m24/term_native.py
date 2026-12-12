"""U57 trusted local CPU encoder. No training data or server needed at query time."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer
from native_public import Assets,FIELDS
from public_words import N,M,MODELS,sha,read

OUT = Path("work/m24/term_native")
CPP = Path("m24/term_native.cpp")
LIB = OUT/"terms.dylib"
NAMES = ("terms4","terms2")
SIDE = "centers rest center_scale residual alpha features tree threshold bias tags".split()


class Terms(ct.Structure):
    _fields_ = [("lex",Assets)]+[(k,ct.c_void_p) for k in SIDE]


def validate(a,bits,n):
    ptr,pieces,bucket,entry,m = [a[k] for k in ("ptr","piece","bucket","entry","mapping")]
    support = len(a["codes"])
    shapes = [(N,1024),(N,),(N,1024),(N,),(n+1,),(len(pieces),),(65537,),(n,),(N,),
              (n,128*bits),(n,16),(n if bits==2 else 0,),(support,1024),(support,),(2*N,),
              (N,512),(n,128*bits),(N,16),(n,16),(n if bits==2 else 0,),(N+n,23),(2,64,61,3),
              (2,64,61),(2,),(N+n,)]
    types = "i1 f4 i1 f4 i4 i4 i4 i4 u2 u1 f4 f4 i1 f4 i4 u1 u1 f4 f4 f4 f4 i4 f8 f8 u1".split()
    for field,shape,dtype in zip(FIELDS+SIDE,shapes,types,strict=True):
        v = a[field]
        if (v.shape!=shape or v.dtype!=np.dtype(dtype) or not v.flags.c_contiguous or not v.flags.aligned
            or (dtype in ("f4","f8") and not np.isfinite(v).all())):
            raise ValueError(field)
    tree = a["tree"]
    if (ptr[0] or ptr[-1]!=len(pieces) or ptr.min()<0 or ptr.max()>len(pieces) or np.diff(ptr).min()<2
        or np.diff(ptr).max()>32 or pieces.min()<0 or pieces.max()>=N or bucket[0] or bucket[-1]!=n
        or bucket.min()<0 or bucket.max()>n or np.diff(bucket).min()<0 or entry.min()<0 or entry.max()>=n
        or not 0<support<=2*N or m.min()< -1 or m.max()>=support or tree[...,0].min()< -1
        or tree[...,0].max()>=56 or tree[...,1:].min()<0 or tree[...,1:].max()>=61):
        raise ValueError("layout")


class TermZero:
    def __init__(self,name="terms4",root=OUT):
        if name not in NAMES or sys.byteorder!="little":
            raise ValueError("name or endianness")
        self.info = info = read(root/"build.json")
        meta = info["models"][name]
        path = root/(name+".npz")
        vocab = root/"tokenizer.json"
        lib = root/"terms.dylib"
        n,bits = meta["n"],meta["bits"]
        if (bits!=int(name[-1]) or n!=M+252317 or sha(path)!=meta["sha"] or sha(lib)!=info["library"]
            or info["tokenizer"]!=MODELS["tokenizer.json"] or sha(vocab)!=info["tokenizer"]
            or info["scripts"]["term_native.py"]!=sha(__file__)):
            raise ValueError("artifact")
        self.tok = Tokenizer.from_file(str(vocab))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=512)
        if self.tok.get_vocab_size()!=N:
            raise ValueError("vocabulary")
        with np.load(path,allow_pickle=False) as f:
            self.arrays = a = {k:f[k] for k in FIELDS+SIDE}
        validate(a,bits,n)
        self.assets = Terms(Assets(*[a[k].ctypes.data for k in FIELDS],bits),*[a[k].ctypes.data for k in SIDE])
        self.run = ct.CDLL(str(lib.resolve())).encode_terms
        self.run.argtypes = [ct.POINTER(Terms),ct.c_void_p,ct.c_int]+[ct.c_void_p]*5
        self.run.restype = ct.c_int

    def encode(self,text,inspect=False):
        ids = np.asarray(self.tok.encode(text).ids,"i4")
        out = np.empty(1024,"f")
        if inspect:
            seg = np.empty(512,"i4")
            x = np.zeros((32,56),"f")
            c = np.zeros((32,2),"f")
            base = np.empty_like(out)
            args = (seg.ctypes.data,x.ctypes.data,c.ctypes.data,base.ctypes.data)
        else:
            args = (None,None,None,None)
        n = self.run(ct.byref(self.assets),ids.ctypes.data,len(ids),out.ctypes.data,*args)
        if n<=0:
            raise ValueError(("encoder",n))
        return (out,seg[:n].tolist(),x,c,base) if inspect else out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Run the local research build. Trusted assets only.")
    parser.add_argument("--model",choices=NAMES,required=True)
    parser.add_argument("--query",required=True)
    args = parser.parse_args()
    print(json.dumps(TermZero(args.model).encode(args.query).tolist(),allow_nan=False))
