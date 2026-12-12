"""U28. Prepare only the compact rows and their original token sequences."""
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from omit_input import PARENT
from word_repeat import digest
from prepare import sha,ROOT

OUT = ROOT/"random_queries"


def prepare():
    u23 = json.loads(Path("m24/u23.json").read_text())
    if digest(PARENT)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]:
        raise ValueError("parent")
    source = ROOT/"syn/vocab.npz"
    if sha(source)!=u23["job"]["sha"] or u23["job"]["script"]!=sha("m24/lex_synthetic.py"):
        raise ValueError("vocabulary")
    OUT.mkdir(exist_ok=False)
    with np.load(source) as f:
        idx,ptr,ids = f["idx"],f["ptr"],f["ids"]
    q = load_file(PARENT/"model.safetensors")
    keep = np.r_[101,102,idx]
    with (OUT/"orth_rows.npz").open("xb") as f:
        np.savez(f,idx=idx,ptr=ptr,ids=ids,q=q["embeddings"][keep],s=q["weights"][keep])
    rec = dict(rows=sha(OUT/"orth_rows.npz"),n=len(idx),source=sha(source),u19=sha("m24/u19.json"),
               teacher=sha("m7src/teacher.py"),rev=u23["job"]["rev"],script=sha(__file__),helper=sha("m24/dict_worker.py"))
    with (OUT/"orth_source.json").open("x") as f:
        json.dump(rec,f)
    print(rec)


if __name__=="__main__":
    prepare()
