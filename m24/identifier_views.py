"""G4. Compare query-only static transformations and an offline reference."""
from pathlib import Path
from string import ascii_lowercase, digits
import hashlib
import re
import time
import numpy as np
import subprocess,sys,tempfile,json
from public_encoder import normalized
from public_words import STELLA,PROMPT,N,read,save,sha
from quad import versions
from dict_worker import teacher

FILE = Path("m24/identifier_views.json")


def centers(full):
    rng = np.random.default_rng(20261212)
    means = np.empty((11,2,1024),"f")
    for (i,j) in np.ndindex(11,2):
        rows = []
        while len(rows)<256:
            kind = rng.integers(0,2,size=i+2)
            kind[0] = j
            if kind.min()==kind.max():
                continue
            s = "".join(a[rng.integers(len(a))] for a in ((ascii_lowercase,digits)[k] for k in kind))
            if s not in ("s3","k8s"):
                rows.append(full.encode(s))
        means[i,j] = np.mean(rows,axis=0)
    return means


def reference(path):
    requests = read(path/"inputs.json")
    encode,t,torch = teacher()
    if t.DEVICE!="mps" or t.QUERY_PREFIX!=PROMPT or t.TEACHER_REV!=STELLA or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    tok,_ = t.load_teacher(dtype=torch.float16)
    for task,items in requests.items():
        for text,tokens in items:
            if tok(PROMPT+text)["input_ids"]!=tok(PROMPT)["input_ids"][:-1]+tokens+[102]:
                raise ValueError("teacher tokens")
        np.save(path/(task+".npy"),encode([x for _,x in items]))
    import transformers
    save(path/"version.json",dict(torch=torch.__version__,transformers=transformers.__version__))


def main(path):
    import forums,prepare
    import identifier_probe as p
    start = time.monotonic()
    full = p.g.frozen()
    parent = read(p.P)
    if sha(p.__file__)!=parent["source"] or sha(p.g.__file__)!=parent["helper"]:
        raise ValueError("source")
    m = centers(full)
    out = dict(probe=sha(p.P),source=sha(__file__),teacher=STELLA,versions=versions(),
               worker=sha("m24/dict_worker.py"),numpy=np.__version__,
               centers=hashlib.sha256(m.tobytes()).hexdigest(),tasks={})
    queued = {}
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
        ids,labels,v,split,center = [],[],[],[],[]
        for text,g in zip(keys,gold,strict=True):
            x,tokens,*_ = full.encode(text,True)
            if max(tokens)>=N:
                continue
            spaced = " ".join(re.findall(r"[a-z]+|[0-9]+",text))
            if spaced.replace(" ","")!=text or " " not in spaced:
                raise ValueError("format")
            ids.append((text,tokens[1:-1]))
            labels.append(g)
            v.append(x)
            split.append(normalized(x+full.encode(spaced)))
            center.append(normalized(x-m[len(text)-2,int(text[0].isdigit())]))
        if len(labels)!=base["miss"]["n"]:
            raise ValueError("mask")
        queued[task] = (ids,labels,v,split,center,base)
    save(path/"inputs.json",{k:x[0] for k,x in queued.items()})
    subprocess.run([".venv-mac/bin/python",__file__,str(path)],check=True,timeout=90)
    out.update(read(path/"version.json"))
    for task,(ids,labels,v,split,center,base) in queued.items():
        d,_,_,_,meta = p.ev.load_task(task)
        if meta!=p.ev.receipt(task)[1]:
            raise ValueError("documents")
        row = out["tasks"][task] = dict(n=len(ids))
        for k,q in dict(full=np.stack(v),split=np.stack(split),center=np.stack(center),stella=np.load(path/(task+'.npy'))).items():
            flags,scores = p.exact(q,d,labels)
            row[k] = dict(hit10=int(flags.any(1).sum()),mean=float(scores.mean()),
                          packed=np.packbits(flags,axis=1).tobytes().hex())
        if row["full"]!=base["miss"]["full"]:
            raise ValueError("reference")
        print(task,len(ids),[(k,r["hit10"],round(r["mean"],5)) for k,r in row.items() if k!="n"],flush=True)
    out["seconds"] = time.monotonic()-start
    save(FILE,out)


if __name__=="__main__":
    if len(sys.argv)==2:
        reference(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            main(Path(tmp))
