"""D25. Private Mac preview of D19 with external dependencies from the current environment."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import fastembed
from fastzero_test import checked,sources,sha,read,save,TermZero

DEST = Path("work/m24/zero-preview")
FILE = Path("m24/d25.json")
MODULES = ("fastzero","term_native","native_public","public_words")


def pins():
    d = read(Path("m24/d19.json"))
    if checked()!=d["conversion"] or sources()!=d["scripts"]:
        raise ValueError("D19 provenance")
    return {"m24/"+k+".py":d["scripts"][k] for k in MODULES} | {
        "work/m24/fastzero/model.safetensors":d["conversion"]["model"],
        "work/m24/fastzero/tokenizer.json":d["conversion"]["tokenizer"],
        "work/m24/term_native/terms.dylib":d["conversion"]["library"]}


def launcher():
    python = shlex.quote(sys.executable)
    fe = shlex.quote(str(Path(fastembed.__file__).resolve().parents[1]))
    return f'#!/bin/sh\nset -eu\nexec {python} -I -B "$(dirname "$0")/query.py" {fe} "$@"\n'


def create(root,files):
    for k,h in files.items():
        if sha(k)!=h:
            raise ValueError(k)
        p = root/k
        p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(k,p)
    shutil.copyfile("m24/preview_query.py",root/"query.py")
    run = root/"query"
    run.write_text(launcher())
    run.chmod(0o700)
    save(root/"manifest.json",dict(internal_only=True,assets=files,command=sha(run),
                                    entry=sha(root/"query.py")))


def check(root,files):
    m = read(root/"manifest.json")
    if (m["assets"]!=files or m["entry"]!=sha("m24/preview_query.py") or m["entry"]!=sha(root/"query.py")
        or not m["internal_only"] or m["command"]!=sha(root/"query")
        or (root/"query").read_text()!=launcher() or root.stat().st_mode&0o077
        or any(sha(root/k)!=h for k,h in files.items())):
        raise ValueError("preview files")
    terms = "red yellow green blue purple violet gold silver apple lemon orange pear book paper table pencil river mountain ocean road tree garden forest island sky cloud lake fire wind sun moon winter summer".split()
    samples = ["how does a heat pump work?", "", "  ", "東京 café ☀", "xqqzkxwv", "one one one",
               "two\nlines\t'quoted' $HOME", " ".join(terms[:32]), " ".join(terms), "x "*601]
    ref = TermZero("terms2")
    vectors = np.stack([ref.encode(s) for s in samples])
    for i,n in ((7,32),(8,33)):
        out,seg,x,_,base = ref.encode(samples[i],True)
        if len(seg)!=n+2 or (n==32 and np.count_nonzero(x.any(axis=1))!=32) or (n==33 and not np.array_equal(out,base)):
            raise ValueError("term boundary")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        env = dict(HOME=tmp,PATH="/usr/bin:/bin",HF_HOME=tmp+"/hf",XDG_CACHE_HOME=tmp+"/cache",TMPDIR=tmp)
        def run(directory,queries):
            return subprocess.run([str((directory/"query").resolve()),*queries],cwd=path,env=env,
                capture_output=True,text=True,timeout=30)
        p = run(root,samples)
        if p.returncode:
            raise RuntimeError(p.stderr)
        a = np.asarray([json.loads(line) for line in p.stdout.splitlines()],dtype="<f4")
        if a.shape!=vectors.shape or a.tobytes()!=vectors.tobytes():
            raise ValueError("output")
        bad = path/"bad"
        bad.mkdir()
        for k in files:
            target = bad/k
            target.parent.mkdir(exist_ok=True,parents=True)
            if k.endswith("tokenizer.json"):
                target.write_bytes(b"{}")
            else:
                target.symlink_to((root/k).resolve())
        for k in ("query.py","query"):
            shutil.copy2(root/k,bad/k)
        p = run(bad,samples[:1])
        if p.returncode==0 or p.stdout or "unrecognized D19 asset" not in p.stderr:
            raise ValueError("changed asset accepted or unrelated failure")
    return dict(script=sha(__file__),entry=m["entry"],d19=sha("m24/d19.json"),assets=files,
                fixtures=len(samples),vectors=hashlib.sha256(a).hexdigest(),altered_tokenizer_rejected=True)


def main():
    files = pins()
    if sys.argv[1:]==["verify"]:
        result = check(DEST,files)
        if result!=read(FILE):
            raise ValueError("changed receipt")
    elif len(sys.argv)==1 and not DEST.exists() and not FILE.exists():
        with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
            root = Path(tmp)
            create(root,files)
            result = check(root,files)
            root.rename(DEST)
        save(FILE,result)
    else:
        raise ValueError("use verify with the existing preview")
    print("verified",result["fixtures"],"vectors and changed tokenizer rejection")


if __name__=="__main__":
    main()
