"""Compare Stella to Zero on the exact same development tasks."""
import json
from pathlib import Path
import sys

import numpy as np
from prepare import ROOT, REV, dataset, sha
from forums import FORUMS, forum

TASKS = ("squad","esci",*FORUMS)


def encode():
    import torch
    import teacher as t
    if t.TEACHER_REV!=REV or not t.QUERY_PREFIX.startswith("Instruct:"):
        raise ValueError("unexpected teacher")
    for task in TASKS:
        path = ROOT / ("query_"+task)
        path.mkdir(exist_ok=False)
        _,texts,_,_,_ = (forum if task in FORUMS else dataset)(task)
        print(task,len(texts),flush=True)
        v = t.encode(texts,prefix=t.QUERY_PREFIX,batch_tokens=4096,dtype=torch.float16,verbose=True)
        np.save(path/"vectors.npy",v)
        rec = dict(n_docs=len(texts),revision=REV,query_order=t.sha_texts(texts),
                   prefix=t.QUERY_PREFIX,script=sha(__file__),torch=torch.__version__,
                   sha256=sha(path/"vectors.npy"),teacher=sha("m7src/teacher.py"))
        (path/"meta.json").write_text(json.dumps(rec,indent=2))
        print(task,"complete",flush=True)


def analyze(out):
    from compare import bootstrap,SEED
    from prepare import get_vectors
    from screen import exact,load_task,discount
    import hashlib
    rng = np.random.default_rng(SEED)
    pairs,results = {},{}
    for task in TASKS:
        d,q,ids,gold,rec = load_task(task)
        query,meta = get_vectors("query_"+task)
        h = hashlib.sha256()
        for text in q:
            h.update(text.encode("utf-8","surrogatepass")+b"\0")
        if h.hexdigest()!=meta["query_order"]:
            raise ValueError("query order")
        hits,s = exact(query,d,gold)
        ref = Path("m24") / ("u1_forums.json" if task in FORUMS else "u1_source.json")
        r = json.loads(ref.read_text())
        if r["tasks"][task]["inputs"]!=rec or sha(ref.with_suffix(".npz"))!=r["paired_sha256"]:
            raise ValueError("changed references")
        with np.load(ref.with_suffix(".npz")) as p:
            if ids!=p[task+"_qids"].tolist():
                raise ValueError("query ids")
            v = np.unpackbits(p[task+"_v1"],axis=1)[:,:10]
            z = (v@discount)/np.cumsum(discount)[p[task+"_ideal_count"]-1]
        diff = s-z
        groups,b = bootstrap(task,ids,diff[:,None],rng)
        results[task] = dict(inputs=meta,v1_ref=sha(ref),n=len(q),groups=groups,
            stella=float(s.mean()),v1=float(z.mean()),delta=float(diff.mean()),
            interval=np.percentile(b,[2.5,97.5]).tolist(),better=int((diff>0).sum()),
            worse=int((diff<0).sum()),positive=float(diff.clip(min=0).mean()),
            negative=float(diff.clip(max=0).mean()))
        pairs[task+"_stella"] = np.packbits(hits,axis=1)
        print(task,{k:v for k,v in results[task].items() if k!="inputs"})
    with out.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,**pairs)
    with out.open("x") as f:
        json.dump(dict(status="Exploratory diagnostic only",tasks=results,
                       scores=sha(out.with_suffix(".npz")),script=sha(__file__),
                       scorer=sha("m24/screen.py"),intervals=sha("m24/compare.py")),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    if sys.argv[1]=="encode":
        encode()
    else:
        analyze(Path(sys.argv[1]))
