"""U29. Local experimental encoder for trusted U16 and U20 artifacts only."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/"work/m24"
OUT = ROOT/"local"
PATHS = dict(weights=ROOT/"words/union/model.safetensors",tokenizer=ROOT/"words/union/tokenizer.json",
             rules=ROOT/"masks/packed.npz",split=OUT/"split.npz")
LIB = OUT/"local.dylib"


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def reference():
    u16 = json.loads((HERE/"u16.json").read_text())["bundles"]["union"]["files"]
    m = json.loads((HERE/"masks.json").read_text())
    return dict(weights=u16["model.safetensors"],tokenizer=u16["tokenizer.json"],rules=m["packed"])


def build():
    from blocks import tokenize
    tok = tokenize()
    OUT.mkdir(exist_ok=False)
    hashes = reference()
    if any(sha(PATHS[k])!=v for k,v in hashes.items()):
        raise ValueError("parent")
    data = json.loads(PATHS["tokenizer"].read_text())
    entries = [e for e in data["added_tokens"] if e["id"]>=30522]
    ids,ptr = [],[0]
    for i in range(0,len(entries),4096):
        part = entries[i:i+4096]
        sub = tok.encode_batch_fast([e["content"] for e in part],add_special_tokens=False)
        for e,r in zip(part,sub,strict=True):
            if e["id"]!=30521+len(ptr) or not e["single_word"] or len(r.ids)<2 or 100 in r.ids:
                raise ValueError("extension")
            ids.extend(r.ids)
            ptr.append(len(ids))
    with PATHS["split"].open("xb") as f:
        np.savez(f,ptr=np.array(ptr,"i4"),ids=np.array(ids,"i4"))
    hashes["split"] = sha(PATHS["split"])
    flags = ["clang++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-ffp-contract=off","-dynamiclib"]
    subprocess.run(flags+[str(HERE/"local_zero.cpp"),"-o",str(LIB)],check=True)
    rec = dict(inputs=hashes,bytes={k:p.stat().st_size for k,p in PATHS.items()},native=sha(LIB),
               sources={k:sha(HERE/k) for k in ("local_zero.cpp","masks.cpp","local_zero.py")},
               flags=flags,compiler=subprocess.check_output(["clang++","--version"],text=True).splitlines()[0])
    with (OUT/"build.json").open("x") as f:
        json.dump(rec,f,indent=2)
    print(rec["bytes"])


class Model(ct.Structure):
    _fields_ = [(k,ct.c_void_p) for k in ("table","scale","ptr","ids","offset","ranges","first","values")]+[("size",ct.c_int32)]


class ExperimentalZero:
    def __init__(self):
        if sys.byteorder!="little":
            raise RuntimeError("packed format")
        self.build = rec = json.loads((OUT/"build.json").read_text())
        if (any(rec["inputs"][k]!=v for k,v in reference().items()) or
            any(sha(p)!=rec["inputs"][k] for k,p in PATHS.items()) or sha(LIB)!=rec["native"] or
            any(sha(HERE/k)!=v for k,v in rec["sources"].items())):
            raise ValueError("artifact mismatch")
        self.tok = Tokenizer.from_file(str(PATHS["tokenizer"]))
        self.tok.enable_truncation(max_length=512)
        self.tok.no_padding()
        q = load_file(PATHS["weights"])
        with np.load(PATHS["split"]) as f:
            ptr,ids = f["ptr"],f["ids"]
        with np.load(PATHS["rules"]) as f:
            pieces = [f[f"arr_{i}"] for i in range(4)]
        self.arrays = [q["embeddings"],q["weights"],ptr,ids,*pieces]
        n = len(q["weights"])
        if (not all(v.dtype==np.dtype(t) and v.flags.c_contiguous and v.flags.aligned
                    for v,t in zip(self.arrays,["i1","f4","i4","i4","u4","u4","u4","f4"],strict=True))
            or q["embeddings"].shape!=(n,1024) or q["weights"].shape!=(n,)
            or ptr.shape!=(n-30522+1,) or ptr[0]!=0 or not (np.diff(ptr)>0).all()
            or ids.shape!=(ptr[-1],) or ids.min()<0 or ids.max()>=30522
            or pieces[0].shape!=(40795,) or pieces[2].shape!=(4096,)):
            raise ValueError("layout")
        self.model = Model(*[v.ctypes.data for v in self.arrays],n)
        self.run = ct.CDLL(str(LIB)).encode_local
        self.run.argtypes = [ct.POINTER(Model),ct.c_void_p,ct.c_int,ct.c_void_p]
        self.run.restype = ct.c_int

    def encode(self,text):
        ids = np.array(self.tok.encode(text).ids,dtype="i4")
        out = np.empty(1024,dtype="f")
        status = self.run(ct.byref(self.model),ids.ctypes.data,len(ids),out.ctypes.data)
        if status:
            raise ValueError(("encoding",status))
        return out


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Trusted local U29 research prototype")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build",action="store_true")
    mode.add_argument("--query")
    args = parser.parse_args()
    if args.build:
        build()
    else:
        print(json.dumps(ExperimentalZero().encode(args.query).tolist(),allow_nan=False))
