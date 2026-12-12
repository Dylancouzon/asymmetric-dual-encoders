"""Replay B2 timing summaries and compare references between MLX process settings."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path("m24")
ARMS = ["mps","mlx32","mlx16"]


def sha(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


def check(mode):
    path = ROOT/f"beir_mlx_{mode}.jsonl"
    rows = iter(map(json.loads,path.read_text().splitlines()))
    header = next(rows)
    assert header==dict(script=sha("beir_mlx.py"),worker=sha("beir_docs.py"),pins=sha("transfer_pins.json"),
                        mlx="0.32.5",device="Apple M5 Ultra",torch="2.8.0")
    controls = []
    samples = {name:[] for name in ARMS}
    speeds = {name:[] for name in ARMS}
    for task in ("cqadup-wordpress","scidocs"):
        doc = next(rows)
        assert doc["task"]==task
        controls.append(doc["shard"])
        for n in (64,256,512):
            times = dict.fromkeys(ARMS,0.)
            outputs = {}
            for rep in range(1 if n==64 else 2):
                for arm in (ARMS[::-1] if rep else ARMS):
                    row = next(rows)
                    assert (row["task"],row["n"],row["arm"],row["rep"])==(task,n,arm,rep)
                    assert row["sec"]>0 and math.isclose(n/row["sec"],row["rate"])
                    assert 0<=row["different"]<=n and 0<=row["maxerr"]<=2 and -1<=row["mincos"]<=1.00000001
                    assert row["repeat"]==(outputs.setdefault(arm,row["sha"])==row["sha"])
                    if arm=="mps":
                        assert row["repeat"] and row["maxerr"]==0 and row["different"]==0
                        controls.append(row["sha"])
                    times[arm]+=row["sec"]
                    samples[arm].append(row)
            if n==64:
                continue
            for arm in ARMS:
                speeds[arm].append(times["mps"]/times[arm])
            print(mode,task,n,*(f"{a} {2*n/times[a]:.2f} ({speeds[a][-1]:.3f}x)" for a in ARMS))
    assert next(rows,None) is None
    for arm,seq in samples.items():
        cos = min(x["mincos"] for x in seq)
        err = max(x["maxerr"] for x in seq)
        same = all(x["repeat"] for x in seq)
        ok = arm=="mlx32" and same and min(speeds[arm])>=1.2 and cos>.999999 and err<.00002
        print(mode,arm,"minimum",cos,"maximum",err,"repeat",same,"eligible",ok)
    return controls


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires checks enabled")
    a = check("default")
    b = check("strict")
    if a!=b:
        raise ValueError("MPS control or input changed between runs")
    if sha("beir_mlx_default.jsonl")!="45fd0409e87ff0de61366fdf676121143abfb45a7cb9179dd1cb3d456372d9f4":
        raise ValueError("default launch record")
    if sha("beir_mlx_strict.jsonl")!="53c918e3e69bcef7772e979977ca9ab281781238d6c0dc065a6ad3f754c37bcb":
        raise ValueError("strict launch record")
    meta,wp,sd = map(json.loads,(ROOT/"beir_mlx_block.jsonl").read_text().splitlines())
    assert meta==dict(script=sha("beir_mlx_block.py"),source=sha("beir_mlx.py"),
                      mlx="0.32.5",torch="2.8.0",tf32="0")
    for task,r in zip(("cqadup-wordpress","scidocs"),(wp,sd),strict=True):
        assert r["task"]==task
        for arm in ARMS[:2]:
            part = r[arm]
            assert part["seconds"]>0 and math.isclose(part["rate"],1024/part["seconds"])
            assert 0<=part["rows"]<=1024 and part["rows"]<=part["coords"]<=part["rows"]*1024
        ratio = r["mlx32"]["rate"]/r["mps"]["rate"]
        ok = ratio>=1.2 and r["mincos"]>.999999 and r["maxerr"]<.00002 and r["mps"]["byte_equal"]
        print(task,"block",ratio,"numerical and speed gate",ok,"changed float16 coordinates",r["mlx32"]["coords"])
    if sha("beir_mlx_block.jsonl")!="519e4a1f33e5b91e3ecf32c31ae9651c3dc9ad55c59c61f7e02049b9eb4a595c":
        raise ValueError("block launch record")
