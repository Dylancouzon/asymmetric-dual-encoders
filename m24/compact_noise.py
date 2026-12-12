"""G20. Paired development benchmark on G9 inputs using the frozen G18 package."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import challenge as g9
import public_eval as ev
from compact_zero import CompactEmbedding
from fastzero_test import control
from generalize import frozen
from public_words import read,sha

ROOT = Path("m24")
TAG = "compact_noise"
CASES = g9.EDITS+g9.LONG
PAIRS = [("clean","v1")]+[(k+"_compact",k+"_"+m) for k in CASES for m in ("v1","full")]


def sources():
    files = ("compact_noise.py","compact_zero.py","compact_build.json","compact_check.json",
             "challenge.py","challenge.json","shared_row.json","fastzero.py","fastzero_test.py","generalize.py")
    hashes = {k:sha(ROOT/k) for k in files}
    check = read(ROOT/"compact_check.json")
    if (any(hashes[k]!=check["sources"][k] for k in ("compact_zero.py","compact_build.json","shared_row.json"))
        or hashes["challenge.py"]!=read(ROOT/"challenge.json")["source"]):
        raise ValueError("parent changed")
    return hashes


def load(rec):
    rec["sources"] = sources()
    small,v1,full = CompactEmbedding(),control(False),frozen()
    cases = read(ROOT/"challenge.json")["cases"]
    def encode(task,texts,_):
        out = {"clean":np.stack(list(small.query_embed(texts,batch_size=64)))}
        for k,seq in zip(CASES,zip(*(g9.variants(s) for s in texts)),strict=True):
            if hashlib.sha256(repr(seq).encode()).hexdigest()!=cases[task][k]["digest"]:
                raise ValueError("input")
            for tag,model in (("v1",v1),("compact",small)):
                out[k+"_"+tag] = np.stack(list(model.query_embed(list(seq),batch_size=64)))
            out[k+"_full"] = np.stack([full.encode(s) for s in seq])
            print(task,k,len(seq),flush=True)
        return out
    return encode


def verify():
    ev.verify(TAG)
    rec = read(ROOT/(TAG+".json"))
    if (rec["sources"]!=sources() or list(rec["changes"])!=[a+" minus "+b for a,b in PAIRS]
        or any(sha(ROOT/(k+".py"))!=h for k,h in rec["scripts"].items())):
        raise ValueError("provenance")
    for tag in ("challenge","shared_row"):
        if sha(ROOT/(tag+".npz"))!=read(ROOT/(tag+".json"))["paired"]:
            raise ValueError("parent flags")
    with np.load(ROOT/(TAG+".npz")) as f,np.load(ROOT/"challenge.npz") as old,np.load(ROOT/"shared_row.npz") as clean:
        for task in ev.TASKS:
            stem = task+"_"
            np.testing.assert_array_equal(f[stem+"clean"],clean[stem+"single"])
            for k in CASES:
                np.testing.assert_array_equal(f[stem+k+"_full"],old[stem+k])
                if k in g9.LONG:
                    np.testing.assert_array_equal(f[stem+k+"_v1"],old[stem+k+"_v1"])


if __name__=="__main__":
    if len(sys.argv)==1:
        ev.evaluate(TAG,load,PAIRS)
    verify()
