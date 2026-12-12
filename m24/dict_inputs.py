"""U26. Distinct ordered word pairs strictly from screened training queries."""
from collections import Counter
from pathlib import Path
import json
import time
import numpy as np

from blocks import tokenize
from prepare import sha,ROOT,REV
from words import FIT,DIGEST
from role_inputs import OUT as ROLES,training

OUT = ROOT/"edge_dictionary"


def split(ids,cont):
    a = []
    for k in ids[1:-1]:
        if cont[k] and a:
            a[-1] += (k,)
        else:
            a.append((k,))
    return a


def collect():
    OUT.mkdir(exist_ok=False)
    rows,_,info = training()
    if sha(FIT)!=DIGEST or info["source"]!=DIGEST:
        raise ValueError("source")
    with np.load(ROLES/"bags.npz") as f:
        inds = f["keep"]
    if len(inds)!=len(rows) or not (np.diff(inds)>0).all():
        raise ValueError("indices")
    all_texts = json.loads(FIT.read_text())
    tok = tokenize()
    cont = [tok.id_to_token(i).startswith("##") for i in range(30522)]
    start = time.monotonic()
    count = Counter()
    for i in range(0,len(inds),4096):
        batch = [all_texts[j] for j in inds[i:i+4096]]
        for e in tok.encode_batch_fast(batch):
            a = split(e.ids,cont)
            if sum(a,())!=tuple(e.ids[1:-1]):
                raise ValueError("token identities")
            count.update(zip(a,a[1:]))
        if i%65536==0:
            print(i+len(batch),len(count),time.monotonic()-start,flush=True)
    words = sorted({g for p in count for g in p})
    lookup = {w:j for j,w in enumerate(words)}
    pairs = sorted(count,key=lambda p:(-count[p],p))
    a = np.asarray([(lookup[u],lookup[v]) for u,v in pairs],dtype="i4")
    n = len(a)
    if len(np.unique(a[:,0].astype("i8")*len(words)+a[:,1]))!=n or max(map(len,words))>200:
        raise ValueError("keys")
    with (OUT/"edge_keys.npz").open("xb") as f:
        np.savez_compressed(f,pairs=a,ptr=np.cumsum([0]+list(map(len,words)),dtype="i4"),ids=np.concatenate(words).astype("i4"))
    job = dict(parent=sha(ROLES/"source.json"),script=sha(__file__),keys=sha(OUT/"edge_keys.npz"),
               rev=REV,teacher=sha("m7src/teacher.py"),n=n,words=len(words),occurrences=sum(count.values()))
    with (OUT/"origin.json").open("x") as f:
        json.dump(job,f,indent=2)
    print(job,flush=True)


if __name__=="__main__":
    collect()
