"""Replay the signed U4/U5 source selection solely for training document counts."""
from pathlib import Path
import hashlib
import tempfile
import os
import sys
import numpy as np
from nano import sha,read,save,BASE,Tokenizer,ROOT


def build():
    sys.path.insert(0,"m24")
    from judgments import select as titles
    from paragraphs import select as contexts
    from forums import FORUMS
    assert tuple(FORUMS)==("physics","programmers")
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    rec=dict(source=sha(__file__),sets={},filters={})
    repo=Path.cwd()
    out=ROOT/"r2"
    total=np.zeros(30522,np.int64)
    count=0
    with tempfile.TemporaryDirectory(dir=out.resolve()) as tmp:
        base=Path(tmp)
        (base/"work/dev").mkdir(parents=True)
        (base/"results").mkdir()
        for k in FORUMS:
            path=f"work/dev/cqadup-{k}.json"
            source=Path(os.environ["M24_INPUT"]).parent/"dev"/Path(path).name
            assert sha(source)==read("m24/u1_forums.json")["tasks"][k]["inputs"]["sources"][path]
            (base/path).symlink_to(source.resolve())
            rec["filters"][k]=sha(source)
        for path in ("m24","results/m7_trainmix_revisions.json"):
            (base/path).symlink_to(repo/path)
        try:
            os.chdir(base)
            for tag,func,name in (("u5",contexts,"docs"),("u4",titles,"titles")):
                ref=read(f"m24/{tag}_source.json")["manifest"]["inputs"]["data"]
                q,d,labels,r=func()
                assert all(v==ref[k] for k,v in r.items())
                for strings,k in ((q,"queries"),(d,name)):
                    assert hashlib.sha256(b"".join(s.encode()+b"\x00" for s in strings)).hexdigest()==ref[k]["order"]
                rec["sets"][tag]=dict(count=len(d),order=ref[name]["order"],script=ref["script"])
                print(tag,len(d),flush=True)
                for i in range(0,len(d),1024):
                    for row in tok.encode_batch(d[i:i+1024]):
                        total[np.unique(row.ids)]+=1
                count+=len(d)
        finally:
            os.chdir(repo)
    f=out/"df.npy"
    assert total[101]==total[102]==count
    with f.open("xb") as h:
        np.save(h,total)
    rec.update(count=count,digest=sha(f))
    save(out/"df.json",rec)


if __name__=="__main__":
    build()
