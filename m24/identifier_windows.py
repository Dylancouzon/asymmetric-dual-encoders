"""G5. Compose absent alphanumeric terms from existing overlapping trigrams."""
from pathlib import Path
import time
import numpy as np
import forums,prepare
import identifier_probe as p
from public_encoder import normalized
from public_words import N,read,save,sha


def main():
    start = time.monotonic()
    full = p.g.frozen()
    parent = read(p.P)
    if sha(p.__file__)!=parent["source"] or sha(p.g.__file__)!=parent["helper"]:
        raise ValueError("source")
    result = dict(probe=sha(p.P),source=sha(__file__),tasks={})
    for task in p.ev.TASKS:
        d,_,_,_,meta = p.ev.load_task(task)
        ref,orig,_ = p.ev.receipt(task)
        if orig!=meta or parent["tasks"][task]["ref"]!=ref:
            raise ValueError("documents")
        docs = (forums.forum if task in forums.FORUMS else prepare.dataset)(task)[0]
        family,keys,gold = next(p.cases(docs,full.tok))
        base = parent["tasks"][task][family]
        if family!="mixed" or p.digest([keys,gold])!=base["identity"]:
            raise ValueError("order")
        labels,before,after = [],[],[]
        total = excluded = 0
        for text,g in zip(keys,gold,strict=True):
            x,tokens,*_ = full.encode(text,True)
            if max(tokens)>=N:
                continue
            windows = []
            for pos in range(len(text)-2):
                s = text[pos:pos+3]
                if s in ("s3","k8s"):
                    excluded+=1
                    continue
                windows.append(full.encode(s))
            total += len(windows)
            labels.append(g)
            before.append(x)
            after.append(normalized(x+np.mean(windows,axis=0)) if windows else x)
        if len(labels)!=base["miss"]["n"]:
            raise ValueError("mask")
        row = result["tasks"][task] = dict(n=len(labels),windows=total,excluded=excluded)
        for k,q in (("full",before),("combine",after)):
            flags,scores = p.exact(np.stack(q),d,labels)
            row[k] = dict(hit10=int(flags.any(1).sum()),mean=float(scores.mean()),
                          packed=np.packbits(flags,axis=1).tobytes().hex())
        if row["full"]!=base["miss"]["full"]:
            raise ValueError("reference")
        print(task,len(labels),[(row[k]["hit10"],row[k]["mean"]) for k in ("full","combine")],flush=True)
    result["seconds"] = time.monotonic()-start
    save(Path("m24/identifier_windows.json"),result)


if __name__=="__main__":
    main()
