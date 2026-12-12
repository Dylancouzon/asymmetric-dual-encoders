"""R8. Compare single-pass competition across all terms and pieces."""
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from dev import HOME, TASKS, evaluate, normalized, sha, read
from generalize import frozen, variant
from public_words import N


def bind(root):
    lib = root/"linear.dylib"
    cmd = ["clang++","-std=c++17","-O3","-dynamiclib","m27/linear.cpp","-o",str(lib)]
    subprocess.run(cmd,check=True)
    fn = ct.CDLL(str(lib.resolve())).shift
    fn.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
    fn.restype = ct.c_int
    def delta(model,ids):
        x = np.ascontiguousarray(ids,"i4")
        d = np.empty(1024,"f")
        n = fn(ct.byref(model.assets),x.ctypes.data,len(x),d.ctypes.data)
        if n<0 or not np.isfinite(d).all():
            raise ValueError("bad shift")
        return d
    return delta


def run(root):
    delta = bind(root)
    full = frozen()
    pieces = variant(full,disable_words=True)
    w = pieces.arrays["table"]*pieces.arrays["weight"][:,None]
    for n in (1,5,16,64,510):
        ids = [101,*np.random.default_rng(n).integers(999,N,size=n).tolist(),102]
        k,c = np.unique(ids[1:-1],return_counts=True)
        v = w[k]*np.sqrt(c.astype("f"))[:,None]
        a = normalized(w[k])
        b = np.maximum(-1,-((a@a.T).sum(1)-1)*min(1,12/len(k))/3)
        ref = (b@v)/np.linalg.norm(w[101]+w[102]+v.sum(0))
        np.testing.assert_allclose(delta(pieces,ids),ref,atol=1.e-6)
    meta = dict(script=sha(__file__),cpp=sha("m27/linear.cpp"),d19=sha("m24/d19.json"),
                deps=[sha("m24/"+p) for p in ("term_native.cpp","native_public.cpp","generalize.py")])
    def encode(texts,z):
        out = {}
        for model,key,top in ((pieces,"fallback","shared"),(full,"lexical","u57")):
            rows = [model.encode(s,True) for s in texts]
            base = np.stack([r[-1] for r in rows])
            tree = np.stack([r[0] for r in rows])
            d = np.stack([delta(model,r[1]) for r in rows])
            out.update({key:base,top:tree,key+"_plus":normalized(base+d),top+"_plus":normalized(tree+d)})
        return out
    evaluate("linear",encode,meta,[(k+"_plus",k) for k in ("fallback","shared","lexical","u57")]+
             [("lexical_plus","u57"),("shared_plus","fallback")],extra=True)
    with np.load(HOME/"linear.npz") as new,np.load("m24/generalize.npz") as old:
        for task in TASKS:
            for name in ("fallback","shared","lexical","u57"):
                np.testing.assert_array_equal(new[task+"_"+name],old[task+"_"+("full" if name=="u57" else name)])
    print("G1 flags verified")


if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=HOME) as root:
        run(Path(root))
