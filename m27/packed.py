"""R10 private query adapter. Trusted local files only. No training imports."""
import ctypes as ct
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path("work/m27/packed")
N = 30522
FIELDS = "table scale flags mapping codes steps chars char_steps index cross cross_scale axes spelling".split()
KINDS = dict(lite=(8,False,False),hybrid=(8,True,False),small=(4,True,False),
             codes=(8,False,True),tiny=(4,False,True),joint=(8,True,True),
             add=(8,False,True),lean=(4,False,True),plus=(8,True,True))


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


class Model(ct.Structure):
    _fields_ = [(k,ct.c_void_p) for k in FIELDS]+[("width",ct.c_int)]


def layout(kind):
    w,ch,co = KINDS[kind]
    out = dict(table=("i1" if w==8 else "u1",(N,w*128)),scale=("f4",(N,1 if w==8 else 16)),
               flags=("u2",(N,)),mapping=("i4",(2*N,)),codes=("u1",(30129,512)),steps=("f4",(30129,16)))
    if ch:
        out.update(chars=("u1",(32768,512)),char_steps=("f4",(32768,16)))
    if co:
        bilinear = kind in ("codes","tiny","joint")
        rows = 12216 if bilinear else 4008
        out.update(index=("i4",((6 if bilinear else 2)*N,)),cross=("u1",(rows,512)),
                   cross_scale=("f4",(rows,16)),spelling=("u2",(N,)))
        if bilinear:
            out["axes"]=("f4",(N,4))
    return out


class Query:
    def __init__(self,kind="codes",root=ROOT):
        self.kind=kind
        width,self.char,self.cross = KINDS[kind]
        self.meta = json.loads((root/"manifest.json").read_text())
        for name in ("tokenizer.json","encoder.dylib",kind+".bin"):
            f = root/name
            r = self.meta["files"][name]
            if f.stat().st_size!=r["bytes"] or sha(f)!=r["sha"]:
                raise ValueError("bad package: "+name)
        self.tok = Tokenizer.from_file(str(root/"tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=512)
        if self.tok.get_vocab_size()!=N or self.tok.encode("").ids!=[101,102]:
            raise ValueError("tokenizer")
        self.data = np.memmap(root/(kind+".bin"),mode="r",dtype="u1")
        pos=0
        a = self.arrays = {}
        for name,(dtype,shape) in layout(kind).items():
            a[name]=np.ndarray(shape,dtype,buffer=self.data,offset=pos)
            pos+=a[name].nbytes
        if pos!=len(self.data) or a["mapping"].min() < -1 or a["mapping"].max()>=len(a["codes"]):
            raise ValueError("package layout")
        if self.cross and (a["index"].min()<0 or a["index"].max()>=len(a["cross"])):
            raise ValueError("role index")
        self.model = Model(*[a[k].ctypes.data if k in a else None for k in FIELDS],width)
        self.fn = ct.CDLL(str((root/"encoder.dylib").resolve())).encode27
        self.fn.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_char_p,ct.c_int,ct.c_void_p]
        self.fn.restype = ct.c_int

    def encode(self,text):
        ids = np.asarray(self.tok.encode(text).ids,dtype="i4")
        data = " ".join(text[:2048].lower().split()).encode() if self.char else b""
        out = np.empty(1024,"f")
        if self.fn(ct.byref(self.model),ids.ctypes.data,len(ids),data,len(data),out.ctypes.data)<0:
            raise ValueError("encoder input")
        return out

    def query_embed(self,query,batch_size=64):
        for s in ([query] if isinstance(query,str) else query):
            yield self.encode(s)
