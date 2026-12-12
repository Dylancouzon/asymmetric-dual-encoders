"""U35. Prepare screened training token IDs with links to the compact rows."""
import json
from pathlib import Path
import numpy as np
from blocks import tokenize
from dict_inputs import split
from prepare import ROOT,REV,sha
from role_inputs import source,training,OUT as ROLES
from words import DIGEST

OUT = ROOT/"states"
VOCAB = ROOT/"syn/vocab.npz"


def main():
    rows,_,info = training()
    if (info!=json.loads(Path("m24/u24.json").read_text())["job"]["inputs"] or info["source"]!=DIGEST
        or sha(VOCAB)!=json.loads(Path("m24/u23.json").read_text())["job"]["sha"]):
        raise ValueError("source")
    texts,y = source()
    with np.load(ROLES/"bags.npz") as f:
        keep = f["keep"]
    if len(rows)!=len(keep) or np.diff(keep).min()<1:
        raise ValueError("filter")
    del rows
    tok = tokenize()
    cont = [tok.id_to_token(i).startswith("##") for i in range(30522)]
    with np.load(VOCAB) as f:
        idx,ptr,ids = f["idx"],f["ptr"],f["ids"]
    words = {tuple(ids[i:j].tolist()):k for k,(i,j) in enumerate(zip(ptr,ptr[1:]))}
    if len(words)!=len(idx):
        raise ValueError("words")
    tokens,links,offsets = [],[],[0]
    for i in range(0,len(keep),4096):
        seq = tok.encode_batch_fast([texts[j] for j in keep[i:i+4096]])
        for e in seq:
            groups = split(e.ids,cont)
            if sum(groups,())!=tuple(e.ids[1:-1]):
                raise ValueError("pieces")
            for g in groups:
                tokens.extend(g)
                links.extend([words.get(g,-1)]+[-2]*(len(g)-1))
            offsets.append(len(tokens))
    tokens,links,offsets = [np.asarray(a,"i4") for a in (tokens,links,offsets)]
    n = np.bincount(links[links>=0],minlength=len(idx))
    OUT.mkdir(exist_ok=False)
    p = OUT/"states_input.npz"
    with p.open("xb") as f:
        np.savez_compressed(f,tokens=tokens,links=links,offsets=offsets,counts=n)
    job = dict(script=sha(__file__),worker=sha("m24/states_worker.py"),teacher=sha("m7src/teacher.py"),
               helper=sha("m24/dict_worker.py"),rev=REV,u24=sha("m24/u24.json"),u23=sha("m24/u23.json"),
               vocab=sha(VOCAB),input=sha(p),n=len(keep),active=int((n>=8).sum()),longest=int(np.diff(offsets).max()))
    with (OUT/"states_job.json").open("x") as f:
        json.dump(job,f,indent=2)
    print(job,flush=True)


if __name__=="__main__":
    main()
