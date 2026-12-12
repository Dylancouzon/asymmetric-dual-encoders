"""G6. Separate exhaustive coverage from literal retrieval on development data."""
from collections import Counter
from itertools import product
from pathlib import Path
from string import ascii_lowercase,digits
import numpy as np
import forums,prepare
import identifier_probe as p
from public_words import N,read,save,sha


def inventory(full):
    result = {}
    for length in (2,3):
        count = Counter()
        for seq in product(ascii_lowercase+digits,repeat=length):
            s = "".join(seq)
            if s.isalpha() or s.isdigit() or s in ("s3","k8s"):
                continue
            raw = full.tok.encode(s).ids[1:-1]
            if full.tok.decode(raw)!=s or 100 in raw:
                raise ValueError("round trip")
            x = full.encode(s,True)[1][1:-1]
            if len(x)==1 and x[0]>=N:
                i = x[0]-N
                a,b = full.arrays["ptr"][i:i+2]
                if full.arrays["piece"][a:b].tolist()!=raw:
                    raise ValueError("wrong spelling")
                count["dedicated"]+=1
            elif x==raw:
                count["original" if len(raw)==1 else "fragmented"]+=1
            else:
                raise ValueError("unexpected grouping")
        if sum(count.values())!=36**length-26**length-10**length-1:
            raise ValueError("count")
        result[str(length)] = dict(count)
    return result


def summarize(flags,ideal):
    w = 1/np.log2(np.arange(2,12))
    hit = flags.any(1)
    scores = (flags[:,:10]@w)/w.cumsum()[ideal-1]
    return dict(hits=int(hit.sum()),mean=float(scores.mean())),hit


def main():
    parent = read(p.P)
    p.verify(parent)
    if parent["helper"]!=sha(p.g.__file__):
        raise ValueError("encoder")
    full = p.g.frozen()
    out = dict(probe=sha(p.P),source=sha(__file__),inventory=inventory(full),tasks={})
    print(out["inventory"],flush=True)
    for task in p.ev.TASKS:
        docs = (forums.forum if task in forums.FORUMS else prepare.dataset)(task)[0]
        family,keys,gold = next(p.cases(docs,full.tok))
        base = parent["tasks"][task][family]
        if family!="mixed" or p.digest([keys,gold])!=base["identity"]:
            raise ValueError("identity")
        used = np.array([max(full.encode(s,True)[1])>=N for s in keys])
        short = np.array([len(s)<=3 for s in keys])
        result = out["tasks"][task] = {}
        for group,mask in (("hit",used),("miss",~used)):
            g = base[group]
            if mask.sum()!=g["n"] or g["ideal"]!=[min(10,len(s)) for s,m in zip(gold,mask,strict=True) if m]:
                raise ValueError("partition")
            for tag,subset in (("short",short[mask]),("long",~short[mask])):
                if not subset.any():
                    continue
                row = result[group+"_"+tag] = dict(n=int(subset.sum()))
                paired = {}
                for k in ("v1","full","shared"):
                    packed = np.frombuffer(bytes.fromhex(g[k]["packed"]),dtype="u1")
                    flags = np.unpackbits(packed).reshape(g["n"],16)
                    row[k],paired[k] = summarize(flags[subset],np.array(g["ideal"])[subset])
                row["new"] = int((paired["full"]&~paired["v1"]).sum())
                row["lost"] = int((paired["v1"]&~paired["full"]).sum())
        print(task,result.get("hit_short"),flush=True)
    save(Path("m24/identifier_length.json"),out)


if __name__=="__main__":
    main()
