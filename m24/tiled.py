"""D23. Keep the U57 binaries intact and run an alternate exact dot product schedule."""
import ctypes as ct
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
import deployment_limits as limits
from fastzero import LocalTextEmbedding
from fastzero_timing import checked,sources,read,save,sha,loader,h

FILE = Path("m24/d23.json")
MODELS = ("adapter","tile","v1")
HEADER = Path("m24/tiled_dots.h")
CPP = Path("m24/term_native.cpp")


def build(root,rec):
    code = CPP.read_text()
    start = code.index("        ga[i][i]=gb[i][i]=0;")
    end = code.index("    float v[dim]={}",start)
    s = code[:start]+"""    }
    gram(a,a,ga,k,true);
    gram(b,b,gb,k,true);
    gram(a,b,cross,k,false);
"""+code[end:]
    s = s.replace('extern "C" int encode_terms','#include "tiled_dots.h"\nextern "C" int encode_terms')
    lib = root/"alternate.dylib"
    scratch = root/"alternate.cpp"
    scratch.write_text(s)
    args = ["clang++","-O3","-std=c++17","-Wall","-Wextra","-Werror","-ffp-contract=off","-dynamiclib","-Im24"]
    subprocess.run(args+[str(scratch),"-o",str(lib)],check=True)
    rec.update(args=args,derived=sha(scratch),binary=sha(lib),
               compiler=subprocess.check_output(["clang++","--version"],text=True).splitlines()[0])
    return ct.CDLL(str(lib.resolve())).encode_terms


def api(fn):
    obj = LocalTextEmbedding()
    core = obj.model._native
    fn.argtypes,fn.restype = core.run.argtypes,core.run.restype
    core.run = fn
    return obj


def parity(fn):
    standard = LocalTextEmbedding().model._native
    alternate = api(fn).model._native
    vocab = sorted(w for w,k in standard.tok.get_vocab().items() if k>=999 and w.isascii() and w.isalpha())
    cases = [" ".join(vocab[:k]) for k in range(35)]+["[UNK]","aa bb aa","   ","x "*700,"5th テスト","🤔"]
    panels = dict(edge=cases,stress=limits.make())
    for task in h.TASKS:
        panels[task] = h.load_task(task)[1]
    record = {}
    for key,texts in panels.items():
        digest = hashlib.sha256()
        for i,s in enumerate(texts):
            x = standard.encode(s,inspect=True)
            y = alternate.encode(s,inspect=True)
            if x[1]!=y[1]:
                raise ValueError("segmentation")
            for j in (0,2,3,4):
                if x[j].tobytes()!=y[j].tobytes():
                    raise ValueError((key,i,j))
                digest.update(y[j])
        record[key] = [len(texts),digest.hexdigest()]
        print("parity",key,len(texts),flush=True)
    return record


def results(rec):
    if (rec["script"]!=sha(__file__) or rec["timings"]!=sha(FILE.with_suffix(".npz"))
        or rec["prior"]!=sha("m24/d22.json") or rec["harness"]!=sha("m24/deployment_limits.py")
        or rec["header"]!=sha(HEADER) or rec["cpp"]!=sha(CPP)):
        raise ValueError("receipt")
    with np.load(FILE.with_suffix(".npz")) as f,np.load("m24/d22.npz") as old:
        for k in ("order","kinds"):
            np.testing.assert_array_equal(f[k],old[k])
        np.testing.assert_array_equal(f["shifts"],old["shifts"][[2,2,0]])
        a = f["times"]
        if a.shape!=(4,3,1152,3) or (np.diff(a,axis=-1)<=0).any():
            raise ValueError("timings")
    out = {}
    for j,k in enumerate(MODELS):
        start,mid,end = a[:,j].reshape(4,128,len(limits.LENGTHS),3).transpose(3,0,1,2)
        out[k] = dict(encode_ms=(np.quantile(mid-start,[.5,.95],axis=(0,1)).T/1.e6).tolist(),
                      overall_ms=(np.quantile(end-start,[.5,.95],axis=(0,1)).T/1.e6).tolist())
        print(k,np.round(out[k]["overall_ms"],4))
    return out


def run():
    if FILE.exists() or FILE.with_suffix(".npz").exists():
        raise FileExistsError(FILE)
    p = read(Path("m24/d19.json"))
    if (checked()!=p["conversion"] or sources()!=p["scripts"]
        or read(Path("m24/d22.json"))["timings"]!=sha("m24/d22.npz")):
        raise ValueError("parent")
    start = time.monotonic()
    rec = dict(script=sha(__file__),prior=sha("m24/d22.json"),harness=sha(limits.__file__),
               header=sha(HEADER),cpp=sha(CPP),lengths=list(limits.LENGTHS),models=list(MODELS))
    with tempfile.TemporaryDirectory() as d:
        fn = build(Path(d),rec)
        rec["parity"] = parity(fn)
        def load(k):
            if k!="tile":
                return loader(k)
            obj = api(fn)
            return lambda s:next(obj.query_embed(s))
        # Dispatch and destination overrides exist only for this scratch process.
        limits.FILE,limits.MODELS,limits.loader = FILE,MODELS,load
        h.measure = limits.measure
        h.main()
    rec.update(seconds=time.monotonic()-start,timings=sha(FILE.with_suffix(".npz")))
    if rec["seconds"]>720:
        raise RuntimeError("cap")
    save(FILE,dict(rec,results=results(rec)))


if __name__=="__main__":
    if sys.argv[1:]==["verify"]:
        r = read(FILE)
        if results(r)!=r["results"]:
            raise ValueError("replay")
    else:
        run()
