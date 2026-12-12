"""U44. Independently train grammar trees on generated public inputs."""
import ctypes as ct
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from synthetic import OUT,BASE,HALF,samples,sha,read,save,versions,STELLA,PROMPT
from public_encoder import PublicZero,normalized,matrix

LIB = OUT/"synthetic.dylib"
NODE = np.dtype([("test","i4"),("value","f4")])
ARMS = ["half_a","half_b","grammar"]


def library():
    lib = ct.CDLL(str(LIB.resolve()))
    lib.train.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]
    lib.predict.argtypes = lib.train.argtypes[:-1]
    lib.train.restype = lib.predict.restype = None
    return lib


def flatten(rows):
    x = np.concatenate(rows).astype("i4")
    ptr = np.cumsum([0]+list(map(len,rows)),dtype="i4")
    if len(x) and (x.min()<0 or x.max()>=30522):
        raise ValueError("range")
    return x,ptr


def interpret(model,row):
    f = set(row)
    for i,j in zip(row,row[1:]):
        f.add(30522+((i*2654435761^j*2246822519)&8191))
    if row:
        f.update((30522+8192+row[0]%1024,30522+9216+row[-1]%1024))
    f.add(30522+10240+min(len(row),31))
    out = np.zeros(1024,"f")
    for j,trees in enumerate(model):
        for tree in trees:
            i = 1
            while tree[i]["test"]>=0:
                i = i*2+int(tree[i]["test"] in f)
            out[j]+=tree[i]["value"]
    return out


def predict(lib,model,rows):
    if model.shape!=(1024,4,512) or model.dtype!=NODE or not model.flags.c_contiguous:
        raise ValueError("trees")
    x,p = flatten(rows)
    result = np.empty((len(rows),1024),"f")
    lib.predict(x.ctypes.data,p.ctypes.data,len(rows),model.ctypes.data,result.ctypes.data)
    for i in (0,len(rows)//2,len(rows)-1):
        np.testing.assert_allclose(result[i],interpret(model,rows[i]),atol=1.e-6)
    return result


def fit(lib,rows,residual):
    x,p = flatten(rows)
    y = np.ascontiguousarray(residual.T,dtype="f")
    if y.shape!=(1024,len(rows)) or not np.isfinite(y).all():
        raise ValueError("target")
    model = np.zeros((1024,4,512),dtype=NODE)
    start = time.monotonic()
    lib.train(x.ctypes.data,p.ctypes.data,len(rows),y.ctypes.data,model.ctypes.data,8)
    print("fit",len(rows),time.monotonic()-start,flush=True)
    predict(lib,model,rows[:128])
    return model


def compile_rules():
    if LIB.exists():
        raise FileExistsError(LIB)
    args = ["clang++","-O3","-std=c++17","-dynamiclib","m24/rules.cpp","-o",str(LIB)]
    subprocess.run(args,check=True)
    return dict(command=args,compiler=subprocess.check_output(["clang++","--version"],text=True).splitlines()[0],
                cpp=sha("m24/rules.cpp"),library=sha(LIB))


def check():
    import tempfile
    global LIB
    with tempfile.TemporaryDirectory() as tmp:
        LIB = Path(tmp)/"smoke.dylib"
        compile_rules()
        lib = library()
        rng = np.random.default_rng(303)
        rows = [rng.integers(1000,1008,k).tolist() for k in range(16) for _ in range(64)]
        y = rng.normal(size=(len(rows),1024)).astype("f")
        for n in (64,1024):
            fit(lib,rows[:n],y[:n])


def train():
    start = time.monotonic()
    info,rows = samples()
    worker = read(OUT/"probe.json")
    if (worker["inputs"]!=info or worker["prefix"]!=PROMPT or worker["rev"]!=STELLA
        or worker["teacher"]!=versions() or worker["out"]!=sha(OUT/"target.npy")
        or worker["helper"]!=sha("m24/dict_worker.py") or worker["agreement"]<.999):
        raise ValueError("training inputs")
    rec = dict(build=compile_rules(),script=sha(__file__),encoder=sha("m24/public_encoder.py"),
               teacher=worker,files={},numpy=np.__version__)
    lib = library()
    model = PublicZero()
    residual = np.load(OUT/"target.npy")
    for i in range(0,len(rows),4096):
        part = rows[i:i+4096]
        parsed = [model.parse([101,*x,102]) for x in part]
        if any(missing for _,missing in parsed):
            raise ValueError("content missing")
        x = matrix([row for row,_ in parsed],len(model.w))
        baseline = normalized(x@model.w)
        np.testing.assert_allclose(baseline[:4],model.encode(model.tok.decode_batch(part[:4])),atol=1.e-6)
        residual[i:i+len(part)] -= baseline
    del model
    def write(tag,array):
        p = OUT/(tag+".npy")
        with p.open("xb") as f:
            np.save(f,array)
        rec["files"][tag] = sha(p)
    write("offset",residual.mean(0,dtype="d").astype("f"))
    for s in (128,1024):
        fit(lib,rows[:s],residual[:s])
    for name,q in zip(ARMS,[slice(0,HALF),slice(HALF,None),slice(None)],strict=True):
        write(name,fit(lib,rows[q],residual[q]))
        if time.monotonic()-start>900:
            raise ValueError("budget")
    rec["seconds"] = time.monotonic()-start
    save(OUT/"trained.json",rec)


if __name__=="__main__":
    {"check":check,"train":train}[sys.argv[1]]()
