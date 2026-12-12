"""U21. Screened numeric sequences and raw sum lengths for teacher token deletions."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from safetensors.numpy import load_file
from compare import SEED
from blocks import tokenize
from words import FIT,DIGEST
from universal import sha,ROOT
from word_repeat import digest

OUT = ROOT/"omit"
PARENT = ROOT/"words/wp64"


def prepare():
    OUT.mkdir(exist_ok=False)
    sample = ROOT/"compiled_rules/sample.npy"
    u18 = json.loads(Path("m24/u18.json").read_text())
    u19 = json.loads(Path("m24/u19.json").read_text())
    if sha(FIT)!=DIGEST or sha(sample)!=u18["sample"] or digest(PARENT)!=u19["bundles"]["wp64"]:
        raise ValueError("provenance")
    original = tokenize()
    tokenizer = Tokenizer.from_file(str(PARENT/"tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=512)
    all_text = json.loads(FIT.read_text())
    texts = [all_text[i] for i in np.load(sample)[:32768]]
    q = load_file(PARENT/"model.safetensors")
    w = q["embeddings"]*q["weights"][:,None]
    valid = [original.id_to_token(i).isalpha() and i>=999 for i in range(30522)]
    cont = [original.id_to_token(i).startswith("##") for i in range(30522)]
    rng = np.random.default_rng(SEED)
    groups,compact = [],[]
    for a,b in zip(original.encode_batch_fast(texts),tokenizer.encode_batch_fast(texts),strict=True):
        ids = a.ids[1:-1]
        if not (2<=len(ids)<=100):
            continue
        c,d = Counter(ids),Counter(b.ids)
        options = [j for j,k in enumerate(ids) if c[k]==1 and d[k]==1 and valid[k]
                   and (j==len(ids)-1 or not cont[ids[j+1]])]
        if not options:
            continue
        pos = sorted(rng.permutation(options)[:4].tolist())
        idx,num = np.unique(b.ids,return_counts=True)
        raw = np.sqrt(num.astype("f"))@w[idx]
        groups.append([ids,pos,float(np.linalg.norm(raw))])
        compact.append(b.ids)
    for name,v in [("omit.json",groups),("compact.json",compact)]:
        with (OUT/name).open("x") as f:
            json.dump(v,f,separators=(",",":"))
    rec = dict(script=sha(__file__),parent=sha("m24/u19.json"),seed=SEED,sample=sha(sample),source=DIGEST,
               compact=sha(OUT/"compact.json"),worker=sha("m24/omit_worker.py"),teacher=sha("m7src/teacher.py"),
               inputs=sha(OUT/"omit.json"),n=len(groups),edits=sum(len(g[1]) for g in groups))
    (OUT/"local.json").write_text(json.dumps(rec))
    print(rec)


if __name__=="__main__":
    prepare()
