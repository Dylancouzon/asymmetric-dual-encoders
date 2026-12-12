"""D26. Check byte identity after a new CPU fit and pack from cached parents."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from public_words import sha,read,save

FILE = Path("m24/d26.json")
WORK = Path("work/m24")
STAGES = [
    ("term_features","term_features/data.json","u56","training"),
    ("term_fit","term_features/model.json","u56","meta"),
    ("term_build","term_native/build.json","u57","build"),
    ("fastzero_pack","fastzero/conversion.json","d19","conversion")]


def replay(root):
    start = time.monotonic()
    if os.environ.get("OMP_NUM_THREADS")!="4" or os.environ.get("VECLIB_MAXIMUM_THREADS")!="1":
        raise ValueError("thread settings")
    for path in [Path("m24"),Path("results/m7_trainmix_revisions.json"),
            *[Path("m7src")/(k+".py") for k in ("teacher","_paths","encoders")],
            *[WORK/k for k in ("forms","public_words","natural","rules.dylib","quad","native_public")]]:
        target = root/path
        target.parent.mkdir(exist_ok=True,parents=True)
        target.symlink_to(path.resolve(strict=True))
    out = dict(script=sha(__file__),stages={})
    for name,relative,tag,key in STAGES:
        path = Path("m24")/(name+".py")
        receipt = Path("m24")/(tag+".json")
        expected = read(receipt)[key]
        old = WORK/relative
        fresh = root/old
        if read(old)!=expected or fresh.exists():
            raise ValueError(relative)
        print("start",name,flush=True)
        subprocess.run([sys.executable,"-B","-u",str(path)],cwd=root,check=True,
                       timeout=max(1,600-(time.monotonic()-start)))
        result = read(fresh)
        original = expected.copy()
        seconds = None
        if name!="fastzero_pack":
            seconds = result.pop("seconds")
            if seconds<=0 or original.pop("seconds")<=0:
                raise ValueError("timer")
        if result!=original:
            raise ValueError((name,"metadata mismatch",[k for k in set(result)|set(original)
                              if result.get(k)!=original.get(k)]))
        record = dict(code=sha(path),reference=sha(receipt),original=sha(old),repeat=sha(fresh),seconds=seconds)
        if name=="term_features":
            record.update(shards=len(result["shards"]),n=result["n"],terms=result["terms"])
        elif name=="term_fit":
            record["exports"] = {k:v["sha"] for k,v in result["files"].items()}
        elif name=="term_build":
            record["exports"] = {k:v["sha"] for k,v in result["models"].items()}
            record["library"] = result["library"]
        else:
            record["model"] = result["model"]
        out["stages"][name] = record
        # The locked downstream loaders compare timing fields too. Keep both metadata files.
        if seconds is not None:
            fresh.rename(fresh.with_suffix(".repeat.json"))
            fresh.symlink_to(old.resolve())
        print("matched",name,seconds,flush=True)
    return out


if __name__=="__main__":
    if FILE.exists():
        raise FileExistsError(FILE)
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        save(FILE,replay(Path(temp).resolve()))
