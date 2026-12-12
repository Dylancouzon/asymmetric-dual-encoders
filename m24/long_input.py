"""G7. Keep the message fixed while varying the 32-term bypass."""
import copy
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import numpy as np
import public_eval as ev
import generalize as g
import query_noise as noise
from public_words import read,sha

ROOT = Path("m24")
TAG = "long_input"


def extend(full,folder,r):
    build = read(ROOT/"u57.json")["build"]
    src = ROOT/"term_native.cpp"
    original = src.read_text()
    if original.count("limit=32,")!=1 or any(sha(ROOT/x)!=build["scripts"][x]
                                              for x in ("term_native.cpp","native_public.cpp")):
        raise ValueError("source change")
    cpp,lib = folder/"wide.cpp",folder/"wide.dylib"
    cpp.write_text(original.replace("limit=32,","limit=80,"))
    flags = ["clang++","-O3","-std=c++17","-Wall","-Wextra","-Werror","-ffp-contract=off","-dynamiclib"]
    if flags!=build["flags"]:
        raise ValueError("compiler")
    subprocess.run(flags+["-Im24",str(cpp),"-o",str(lib)],check=True)
    r.update(cpp=sha(cpp),library=sha(lib),flags=flags,
             compiler=subprocess.check_output(["clang++","--version"],text=True).splitlines()[0])
    obj = copy.copy(full)
    obj.run = ct.CDLL(str(lib.resolve())).encode_terms
    obj.run.argtypes = full.run.argtypes
    obj.run.restype = full.run.restype
    return obj


def focus(full):
    feat = full.arrays["features"]
    @lru_cache(maxsize=32768)
    def norm(word):
        ids = full.encode(word,True)[1][1:-1]
        return sum(float(feat[i,0]) for i in ids)/max(1,sum(float(feat[i,4]) for i in ids))
    def span(s):
        words = list(re.finditer(r"\w+",s))
        if len(words)<=16:
            return s
        x = np.asarray([norm(w[0]) for w in words])
        j = np.convolve(x,np.ones(16),mode="valid").argmax()
        return s[words[j].start():words[j+15].end()]
    return span


def bind(r):
    prior = read(ROOT/"query_noise.json")
    if (sha(noise.__file__)!=prior["source"] or prior["paired"]!=sha(ROOT/"query_noise.npz")
        or prior["u57"]!=sha(ROOT/"u57.json") or sha(g.__file__)!=read(ROOT/"generalize.json")["script"]):
        raise ValueError("provenance")
    r.update(script=sha(__file__),parent=sha(ROOT/"query_noise.json"),helper=sha(g.__file__),cases={})


def verify():
    ev.verify(TAG)
    rec = read(ROOT/(TAG+".json"))
    checks = {}
    bind(checks)
    if any(rec[k]!=v for k,v in checks.items() if k!="cases"):
        raise ValueError("source")
    with np.load(ROOT/(TAG+".npz")) as cur,np.load(ROOT/"query_noise.npz") as old:
        for t in ev.TASKS:
            for k in ("original","paste"):
                np.testing.assert_array_equal(cur[t+"_"+k],old[t+"_"+k+"_v2"])


def main():
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as temp:
        def loader(r):
            bind(r)
            full = g.frozen()
            wide = extend(full,Path(temp),r)
            choose = focus(full)
            def encode(task,texts,_):
                data = r["cases"][task] = {}
                out = {}
                for k,seq in (("original",texts),("paste",[noise.edits(s)[3] for s in texts])):
                    columns = {k:[],k+"_wide":[],k+"_span":[]}
                    changed = skipped = 0
                    for i,s in enumerate(seq):
                        x,ids,*_ = full.encode(s,True)
                        n = len(set(ids[1:-1]))
                        y = wide.encode(s)
                        if (n<=32 or n>80) and x.tobytes()!=y.tobytes():
                            raise ValueError("unchanged path")
                        if n>32:
                            changed+=1
                            skipped+=int(n>80)
                        columns[k].append(x)
                        columns[k+"_wide"].append(y)
                        columns[k+"_span"].append(full.encode(choose(s)) if n>32 else x)
                        if i in (31,511) or (i+1)%4096==0:
                            print(task,k,i+1,round(time.monotonic()-start,2),flush=True)
                        if time.monotonic()-start>180:
                            raise TimeoutError("screen")
                    data[k] = dict(n=len(seq),over32=changed,over80=skipped)
                    out.update({name:np.stack(v) for name,v in columns.items()})
                return out
            return encode
        ev.evaluate(TAG,loader,[(k+"_"+a,k) for k in ("original","paste") for a in ("wide","span")]+
                    [(k,"v1") for k in ("original","original_wide","original_span")])


if __name__=="__main__":
    if len(sys.argv)==1:
        main()
    verify()
