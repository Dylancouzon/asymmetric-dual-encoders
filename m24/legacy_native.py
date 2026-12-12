"""U53. Trusted CPU prototype of U50, with a single original tokenization."""
import ctypes as ct
import json
import subprocess
import sys
import numpy as np
from safetensors.numpy import load_file

from packed_rows import buckets,read,PRIOR
from word_native import N,ROOT,HERE,Model,NativeZero,pack4,PATHS,vocabulary,sha,BASE,TOK,MODEL

OUT = ROOT/"legacy_native"
LIB = OUT/"legacy.dylib"
NAMES = ("legacy4","legacy8")
INPUTS = (BASE/"model.safetensors",BASE/"tokenizer.json",PATHS["rules"])


class Legacy(ct.Structure):
    _fields_ = [("rows",Model),("original",ct.c_void_p),("scale",ct.c_void_p)]


def build():
    from forms import OUT as FORMS,inputs
    from reliable_rows import OUT as SIGNAL
    from word_repeat import digest
    from public_words import save
    parent = read(HERE/"u50.json")
    prior = read(HERE/"u31.json")["build"]
    signal = SIGNAL/"signal_both"
    titles = ROOT/"titles/additional.npz"
    ext = FORMS/"extra.safetensors"
    if (parent["script"]!=sha(HERE/"legacy_transfer.py") or parent["paired"]!=sha(HERE/"u50.npz")
        or any(sha(HERE/(k+".json"))!=h for k,h in parent["refs"].items())
        or prior["files"]["shared.npz"]["sha"]!=sha(PRIOR/"shared.npz")
        or any(sha(HERE/k)!=v for k,v in prior["scripts"].items())
        or digest(signal)!=read(HERE/"u38.json")["artifacts"]["signal_both"]
        or read(HERE/"u37.json")["added_sha"]!=sha(titles)
        or read(HERE/"u48.json")["fit"]["model"]!=sha(ext)
        or any(sha(p)!=prior["files"][p.name]["sha"] for p in INPUTS)):
        raise ValueError("sources")
    with np.load(PRIOR/"shared.npz") as f:
        data = {k:f[k] for k in f.files}
    w = load_file(signal/"model.safetensors")
    data.update(table=w["embeddings"][:N],weight=w["weights"][:N])
    with np.load(titles) as t:
        q = [w["embeddings"][N:],t["embeddings"]]
        s = [w["weights"][N:],t["weights"]]
        data["ptr"] = np.r_[data["ptr"],len(data["piece"])+t["ptr"][1:]].astype("i4")
        data["piece"] = np.r_[data["piece"],t["ids"]].astype("i4")
    known = {tuple(data["piece"][i:j].tolist()) for i,j in zip(data["ptr"],data["ptr"][1:])}
    job,ptr,piece,cat = inputs()
    keep = [i for i,(a,b) in enumerate(zip(ptr,ptr[1:]))
            if cat[i]<3 and tuple(piece[a:b].tolist()) not in known]
    if (len(known)!=len(data["ptr"])-1 or np.bincount(cat[keep]).tolist()!=parent["additional"]
        or job!=read(HERE/"u48.json")["fit"]["job"]):
        raise ValueError("mapping")
    rows = load_file(ext)
    q = np.concatenate([*q,rows["embeddings"][keep]])
    s = np.concatenate([*s,rows["weights"][keep]])
    data["ptr"] = np.r_[data["ptr"],len(data["piece"])+np.cumsum(np.diff(ptr)[keep])].astype("i4")
    data["piece"] = np.r_[data["piece"],np.concatenate([piece[ptr[k]:ptr[k+1]] for k in keep])].astype("i4")
    data["bucket"],data["entry"] = buckets(data["ptr"],data["piece"])
    if len(q)!=len(s) or len(q)+1!=len(data["ptr"]):
        raise ValueError("layout")
    OUT.mkdir(exist_ok=False)
    flags = prior["flags"]
    subprocess.run(flags+[str(HERE/"legacy_native.cpp"),"-o",str(LIB)],check=True)
    scripts = {**prior["scripts"],**{k:sha(HERE/k) for k in ("legacy_native.cpp","legacy_native.py","packed_rows.py","forms.py")}}
    rec = dict(parent=sha(HERE/"u50.json"),u31=sha(HERE/"u31.json"),flags=flags,scripts=scripts,library=sha(LIB),
               compiler=subprocess.check_output(["clang++","--version"],text=True).splitlines()[0],n=len(q),models={})
    for name in NAMES:
        if name=="legacy4":
            pairs = [pack4(q[i:i+4096]*s[i:i+4096,None]) for i in range(0,len(q),4096)]
            x,y = (np.vstack(a) for a in zip(*pairs))
        else:
            x,y = q,s
        path = OUT/(name+".npz")
        with path.open("xb") as f:
            np.savez(f,**data,extra=x,scale=y)
        files = {p.name:dict(sha=sha(p),bytes=p.stat().st_size) for p in (*INPUTS,path)}
        rec["models"][name] = dict(files=files,bytes=sum(v["bytes"] for v in files.values()))
        print(name,len(q),rec["models"][name]["bytes"],flush=True)
    save(OUT/"build.json",rec)


class LegacyZero(NativeZero):
    def __init__(self,name="legacy4"):
        if name not in NAMES or sys.byteorder!="little":
            raise ValueError("layout")
        bits = int(name[-1])
        self.info = m = read(OUT/"build.json")
        path = OUT/(name+".npz")
        files = m["models"][name]["files"]
        if (m["parent"]!=sha(HERE/"u50.json") or m["u31"]!=sha(HERE/"u31.json")
            or any(sha(HERE/k)!=h for k,h in m["scripts"].items()) or m["library"]!=sha(LIB)
            or any(sha(p)!=files[p.name]["sha"] for p in (*INPUTS,path))
            or files["model.safetensors"]["sha"]!=MODEL or files["tokenizer.json"]["sha"]!=TOK
            or files["packed.npz"]["sha"]!=read(HERE/"masks.json")["packed"]):
            raise ValueError("assets")
        self.tok = vocabulary()
        self.original = orig = load_file(INPUTS[0])
        with np.load(path) as f,np.load(PATHS["rules"]) as g:
            keys = "table weight ptr piece bucket entry flags extra scale codes step mapping".split()
            self.arrays = a = [f[k] for k in keys]+[g[f"arr_{i}"] for i in range(4)]
        n = m["n"]
        p,x,b,e = a[2:6]
        h = len(a[9])
        shapes = [(N,1024),(N,),(n+1,),(len(x),),(65537,),(n,),(N,),(n,128*bits),
                  (n,16) if bits==4 else (n,),(h,1024),(h,),(2*N,),(40795,),(len(a[13]),),(4096,),(len(a[15]),)]
        dtypes = "i1 f4 i4 i4 i4 i4 u2".split()+["u1" if bits==4 else "i1"]+"f4 i1 f4 i4 u4 u4 u4 f4".split()
        if (not all(v.shape==shape and v.dtype==np.dtype(t) and v.flags.c_contiguous and v.flags.aligned
                    for v,shape,t in zip(a,shapes,dtypes,strict=True))
            or p[0]!=0 or p[-1]!=len(x) or np.diff(p).min()<2 or np.diff(p).max()>32
            or x.min()<0 or x.max()>=N or b[0]!=0 or b[-1]!=n or np.diff(b).min()<0
            or e.min()<0 or e.max()>=n or a[11].max()>=h):
            raise ValueError("layout")
        self.model = Legacy(Model(*[v.ctypes.data for v in a],bits),orig["embeddings"].ctypes.data,orig["weights"].ctypes.data)
        self.run = ct.CDLL(str(LIB)).legacy_query
        self.run.argtypes = [ct.POINTER(Legacy),ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.run.restype = ct.c_int


if __name__=="__main__":
    if sys.argv[1:]==["--build"]:
        build()
    elif len(sys.argv)==3:
        print(json.dumps(LegacyZero(sys.argv[1]).encode(sys.argv[2]).tolist(),allow_nan=False))
    else:
        raise SystemExit("Specify --build or legacy4|legacy8 and query text.")
