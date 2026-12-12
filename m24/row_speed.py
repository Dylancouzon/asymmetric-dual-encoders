"""S2. D19 loopback replay and D22 broad working set, with a direct reader."""
import os
import sys
import json
from pathlib import Path
import itertools
import subprocess
import numpy as np
import deployment_limits as broad
import fastzero_timing as timing
from row_test import loader,read,sha,save,DYLIB,RowEmbedding

FILE = Path("m24/row_speed.json")
NPZ = FILE.with_suffix(".npz")
NAMES = ("v1","mapped_v1","rows")
CELLS = list(itertools.product(NAMES,(1,4),(10,100)))


def provenance():
    return {k:sha("m24/"+k) for k in ("row_speed.py","row_test.py","row_io.py","row_io.h",
            "fastzero_timing.py","deployment_limits.py","native_timing.py","d19_speed.json","d22.json","u57_speed.json")}


def verify(rec):
    ref = read(Path("m24/d22.json"))
    expected = [r for r in ref["memory"] if r["kind"]=="adapter"]
    if (rec["sources"]!=provenance() or rec["raw"]!=sha(NPZ) or len(rec["memory"])!=3 or
            rec["panel"]!=read(Path("m24/d19_speed.json"))["panel"] or rec["cells"]!=list(map(list,CELLS))):
        raise ValueError("identity")
    for r in rec["memory"]:
        if (not expected or any((r["panel"],r["vectors"])!=(v["panel"],v["vectors"]) for v in expected)
                or [v[0] for v in r["growth"]]!=list(broad.COUNTS) or r["kind"]!="rows"):
            raise ValueError("D22 fidelity")
    print("D22 median",np.median([r["growth"] for r in rec["memory"]],axis=0))
    with np.load(NPZ) as f,np.load("m24/d19_speed.npz") as old:
        for key in ("order","indexes"):
            np.testing.assert_array_equal(f[key],old[key])
        a = f["raw"]
        if a.shape!=(4,12,512,3) or (np.diff(a,axis=3)<=0).any():
            raise ValueError("timer")
        for j,(model,n,k) in enumerate(CELLS):
            m = rec["metrics"][f"{model}_{n}_{k}"]
            first,mid,last = a[:,j].transpose(2,0,1)
            for key,delta in (("ms",last-first),("encode_ms",mid-first)):
                np.testing.assert_allclose(np.quantile(delta,[.5,.95])/1e6,m[key],rtol=0,atol=1e-10)
            wall = last.max(1)-first.min(1)
            np.testing.assert_allclose(2048e9/wall.sum(),m["queries_s"],rtol=0,atol=1e-9)
            np.testing.assert_allclose(np.quantile(last-first,[.5,.95],axis=1).T/1e6,m["passes_ms"],rtol=0,atol=1e-10)
            print(model,n,k,np.round(m["ms"],4))


def main():
    if FILE.exists() or NPZ.exists():
        raise FileExistsError(FILE)
    src = provenance()
    lib = sha(DYLIB)
    bad = RowEmbedding().model._native
    with open("/dev/null","rb") as f:
        os.dup2(f.fileno(),bad.file.fileno())
        try:
            bad.encode("example")
        except ValueError as e:
            if e.args!=(("encoder",-8),):
                raise
        else:
            raise AssertionError("short read")
    del bad
    timing.FILE = FILE
    timing.KINDS = NAMES
    timing.CELLS = timing.h.CELLS = CELLS
    timing.loader = loader
    timing.st["texts"],timing.st["prior"] = timing.panel()
    timing.h.measure = timing.samples
    timing.h.main()
    reports = []
    for i in range(3):
        r = json.loads(subprocess.check_output([sys.executable,__file__,"broad"],text=True,timeout=120))
        print(i,r,flush=True)
        reports.append(r)
    if sha(DYLIB)!=lib:
        raise ValueError("changed library")
    rec = dict(sources=src,library=lib,raw=sha(NPZ),panel=timing.st["prior"]["panel"],cells=list(map(list,CELLS)),
               metrics=timing.st["metrics"],memory=reports)
    verify(rec)
    save(FILE,rec)


if __name__=="__main__":
    if sys.argv[1:]==["verify"]:
        verify(read(FILE))
    elif sys.argv[1:]==["broad"]:
        broad.loader = loader
        broad.memory("rows")
    else:
        main()
