"""S2. Private macOS prototype. Reuse D19 math and the exact local model bytes."""
import ctypes as ct
import mmap
from pathlib import Path
import subprocess
import sys
import numpy as np
from fastzero import (Assets, DEFAULT, FIELDS, LIB, LIBRARY, MODEL, MODELS, SIDE, Terms,
                      LocalTextEmbedding, TermZero, Tokenizer, ZeroQueries, load_safetensors, sha)

OUT = Path("work/m24/row_io")
DYLIB = OUT/"rows.dylib"
SOURCES = ["row_io.h","row_io.py","term_native.cpp","native_public.cpp"]
FLAGS = ["clang++","-O3","-std=c++17","-Wall","-Wextra","-Werror","-ffp-contract=off","-dynamiclib"]


def build():
    # Only the pinned two-bit path is reachable. Keep each row on the stack for its full use.
    text = (Path("m24/row_io.h").read_text() + Path("m24/term_native.cpp").read_text()
            .replace('#include "native_public.cpp"', Path("m24/native_public.cpp").read_text()))
    for old,new in [
        ("add(v,a.original+1024*x[i],","int8_t row[1024]; add(v,fetch(a.original+1024*x[i],row),"),
        ("add(v,a.table+k*1024,","int8_t row[1024]; add(v,fetch(a.table+k*1024,row),"),
        ("const auto *p=a.extra+256*k;","uint8_t row[256]; const auto *p=fetch(a.extra+256*k,row);\n"
         "        float steps[16]; fetch(a.scale+16*k,steps);"),
        ("a.scale[16*k+g]*c;\n            for(int j=0;j<16;", "steps[g]*c;\n            for(int j=0;j<16;"),
        ("if(pos>=0) add(out,a.codes+1024*pos,","int8_t row[1024]; if(pos>=0) add(out,fetch(a.codes+1024*pos,row),"),
        ("const float *step=(first?m.scale:m.residual)+16*k;",
         "float steps[16]; const float *step=fetch((first?m.scale:m.residual)+16*k,steps);"),
        ("const uint8_t *p=(first?m.centers:m.rest)+512*k;",
         "uint8_t row[512]; const uint8_t *p=fetch((first?m.centers:m.rest)+512*k,row);"),
        ("const auto *p=m.rest+256*k;","uint8_t row[256]; const auto *p=fetch(m.rest+256*k,row);"),
        ("const auto *z=m.features+23*id;","float row[23]; const auto *z=fetch(m.features+23*id,row);"),
        ("std::copy_n(m.features+23*keys[i],23,x);","float row[23]; std::copy_n(fetch(m.features+23*keys[i],row),23,x);"),
    ]:
        if text.count(old)!=1:
            raise ValueError(old)
        text = text.replace(old,new)
    text += """
extern "C" int encode_rows(const Terms *m,const int32_t *ids,int n,float *out,int32_t *seg,
                           float *x,float *c,float *base,int fd,uintptr_t start){
    if(m->lex.bits!=2) return -7;
    model_fd=fd;
    origin=start;
    try { return encode_terms(m,ids,n,out,seg,x,c,base); }
    catch(const ReadFailure&){ return -8; }
}
"""
    OUT.mkdir(exist_ok=True)
    src = OUT/"rows.cpp"
    src.write_text(text)
    subprocess.run(FLAGS+[str(src),"-o",str(DYLIB)],check=True)
    return {k:sha(Path("m24")/k) for k in SOURCES} | dict(generated=sha(src),lib=sha(DYLIB),flags=FLAGS)


class RowTerms(TermZero):
    def __init__(self, direct):
        model = DEFAULT/"model.safetensors"
        vocab = DEFAULT/"tokenizer.json"
        if (sys.byteorder!="little" or sha(vocab)!=MODELS["tokenizer.json"]
                or sha(LIB)!=LIBRARY or sha(model)!=MODEL):
            raise ValueError("only exact prevalidated D19 assets")
        self.tok = Tokenizer.from_file(str(vocab))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=512)
        # One virtual range gives every array a known file offset. No dense copy or scan.
        self.file = model.open("rb")
        self.mapping = mmap.mmap(self.file.fileno(),0,access=mmap.ACCESS_READ)
        self.arrays = a = {k:np.ndarray(t.shape,t.dtype,buffer=self.mapping,offset=t.offset)
                           for k,t in load_safetensors(model,mmap=True).items()}
        a["flags"] = a["flags"].view("<u2")
        if any(v.flags.writeable or not v.flags.aligned for v in a.values()):
            raise ValueError("layout")
        self.assets = Terms(Assets(*(a[k].ctypes.data for k in FIELDS),2),*(a[k].ctypes.data for k in SIDE))
        args = [ct.POINTER(Terms),ct.c_void_p,ct.c_int]+[ct.c_void_p]*5
        if direct:
            run = ct.CDLL(str(DYLIB.resolve())).encode_rows
            run.argtypes = args+[ct.c_int,ct.c_size_t]
            run.restype = ct.c_int
            start = np.frombuffer(self.mapping,dtype="u1").ctypes.data
            f = self.file
            self.run = lambda *values:run(*values,f.fileno(),start)
        else:
            self.run = ct.CDLL(str(LIB.resolve())).encode_terms
            self.run.argtypes = args
            self.run.restype = ct.c_int


class RowQueries(ZeroQueries):
    direct = True

    def warmup(self,lengths=None):
        with self._lock:
            if self._native is None:
                self._native = RowTerms(self.direct)


class DemandQueries(RowQueries):
    direct = False


class RowEmbedding(LocalTextEmbedding):
    EMBEDDINGS_REGISTRY = [RowQueries]


class DemandEmbedding(LocalTextEmbedding):
    EMBEDDINGS_REGISTRY = [DemandQueries]
