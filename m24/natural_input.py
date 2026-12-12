"""U54. Fresh screened training questions. Never load the historical training mix."""
from collections import Counter
import hashlib
from pathlib import Path
import sys
import time
import numpy as np

from public_words import MODELS,STELLA,PROMPT,tokenizer,sha,read,save
from dict_worker import teacher
from quad import checkpoint,versions

OUT = Path("work/m24/natural")
REV = Path("results/m7_trainmix_revisions.json")
TOKEN = Path.home()/".cache/huggingface/hub/models--NovaSearch--stella_en_400M_v5/snapshots"/STELLA/"tokenizer.json"
STEP = 4096


def scripts():
    return {k:sha("m24/"+k+".py") for k in ("natural_input","prepare","forums","judgments","overlap",
                                            "public_words","quad","dict_worker")}


def prepare():
    from prepare import ESCI,SQUAD
    from judgments import key,norm
    from overlap import index,windows
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq

    start = time.monotonic()
    revisions = read(REV)["datasets"]
    if revisions["rajpurkar/squad"]!=SQUAD.parent.name or revisions["tasksource/esci"]!=ESCI.parent.name:
        raise ValueError("revisions")
    tok = tokenizer()
    tok.no_truncation()
    t = Tokenizer.from_file(str(TOKEN))
    t.no_padding()
    t.no_truncation()
    prefix = t.encode(PROMPT,add_special_tokens=False).ids
    _,excluded,short,long,_,bags = index()
    reject = short|long
    rec = dict(scripts=scripts(),v1=MODELS,revisions=sha(REV),tokenizer=sha(TOKEN),teacher=versions(),
               sources={},counts={},prefix=PROMPT,rev=STELLA,limit=65536)
    def table(p,columns,filters=None):
        h = sha(p)
        if h!=p.resolve().name:
            raise ValueError("source blob")
        rec["sources"][p.parent.parent.name+"/"+p.name] = h
        return pq.read_table(p,columns=columns,filters=filters)

    def shopping(split,size):
        queries = {}
        files = sorted(ESCI.glob(split+"-*.parquet"))
        if len(files)!=size:
            raise ValueError("source count")
        for p in files:
            a = table(p,["query_id","query"],[("product_locale","=","us")])
            for k,s in zip(a["query_id"].to_pylist(),a["query"].to_pylist(),strict=True):
                s = (s or "").strip()
                if queries.setdefault(str(k),s)!=s:
                    raise ValueError("conflict")
        return queries
    test = list(shopping("test",4).values())
    excluded.update(norm(s) for s in test)
    bags.update(tuple(sorted(e.ids)) for e in tok.encode_batch_fast(test))
    train = shopping("train",11)
    squad = table(SQUAD/"train-00000-of-00001.parquet",["id","question"])
    questions = dict(zip(squad["id"].to_pylist(),squad["question"].to_pylist(),strict=True))
    if len(questions)!=len(squad):
        raise ValueError("id conflict")
    print("source counts",len(train),len(questions),time.monotonic()-start,flush=True)
    rows = []
    for source,texts in (("squad-train:",questions),("esci-us:",train)):
        counts = Counter(total=len(texts))
        digest = hashlib.sha256()
        selected = []
        ordered = sorted(texts,key=lambda k:key(source+k))
        for i in range(0,len(ordered),STEP):
            ids = ordered[i:i+STEP]
            raw = [texts[k].strip() for k in ids]
            pairs = zip(ids,raw,tok.encode_batch_fast(raw),t.encode_batch_fast([PROMPT+s for s in raw]),strict=True)
            for k,s,e,full in pairs:
                words = norm(s)
                bag = tuple(sorted(e.ids))
                if int.from_bytes(key(source+k),"big")%50==0:
                    counts["heldout"]+=1
                elif not words or words in excluded or bag in bags or windows(words,4)&reject:
                    counts["excluded_or_duplicate"]+=1
                elif len(full.ids)>512 or full.ids!=[101,*prefix,*e.ids[1:-1],102]:
                    counts["incompatible"]+=1
                elif len(selected)<rec["limit"]:
                    excluded.add(words)
                    bags.add(bag)
                    selected.append((k,e.ids))
                else:
                    counts["over_limit"]+=1
        if len(selected)%2:
            selected.pop()
            counts["balance"]+=1
        if len(selected)<1024:
            raise ValueError(("source coverage",source,dict(counts)))
        for k,r in selected:
            digest.update((source+k+"\n").encode())
            rows.append(r)
        counts["kept"] = len(selected)
        if sum(counts.values())!=2*len(texts):
            raise ValueError("accounting")
        rec["counts"][source] = dict(counts,ids=digest.hexdigest())
        print(source,counts,time.monotonic()-start,flush=True)
    OUT.mkdir(exist_ok=False)
    path = OUT/"questions.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,ids=np.concatenate(rows).astype("i4"),ptr=np.cumsum([0]+list(map(len,rows)),dtype="i4"))
    rec.update(data=sha(path),n=len(rows),seconds=time.monotonic()-start)
    save(OUT/"job.json",rec)


def inputs():
    path = OUT/"questions.npz"
    job = read(OUT/"job.json")
    if (job["scripts"]!=scripts() or job["teacher"]!=versions() or job["v1"]!=MODELS or job["rev"]!=STELLA
        or job["prefix"]!=PROMPT or job["tokenizer"]!=sha(TOKEN) or job["revisions"]!=sha(REV)
        or job["data"]!=sha(path) or job["n"]%2):
        raise ValueError("job")
    with np.load(path) as f:
        ids,ptr = f["ids"],f["ptr"]
    if (ptr[0]!=0 or ptr[-1]!=len(ids) or len(ptr)!=job["n"]+1 or min(np.diff(ptr))<3
        or not (ids[ptr[:-1]]==101).all() or not (ids[ptr[1:]-1]==102).all()):
        raise ValueError("token layout")
    return job,[ids[i:j].tolist() for i,j in zip(ptr,ptr[1:])]


def probe():
    job,rows = inputs()
    rows = [r[1:-1] for r in rows]
    encode,t,torch = teacher()
    if t.QUERY_PREFIX!=PROMPT or t.TEACHER_REV!=STELLA or t.DEVICE!="mps":
        raise ValueError("teacher")
    start = time.monotonic()
    rec = dict(job=sha(OUT/"job.json"),torch=torch.__version__,parts=[])
    small = encode(rows[:32])
    print("smoke",len(small),time.monotonic()-start,flush=True)
    large = encode(rows[:512])
    agreement = float((small*large[:32]).sum(1).min())
    if agreement<.999:
        raise ValueError("batch agreement")
    print("smoke",len(large),agreement,time.monotonic()-start,flush=True)
    stamp = OUT/"stamp.json"
    if not stamp.exists():
        save(stamp,rec)
    if read(stamp)!=rec:
        raise ValueError("resume")
    rec["agreement"] = agreement
    for i in range(0,len(rows),STEP):
        y,h = checkpoint(OUT,i//STEP,sha(stamp),lambda:encode(rows[i:i+STEP]))
        if i==0:
            _,again = checkpoint(OUT,0,sha(stamp),lambda:1/0)
            if h!=again or (y[:512]*large).sum(1).min()<.999:
                raise ValueError("cache")
        rec["parts"].append(h)
        sec = time.monotonic()-start
        mem = torch.mps.driver_allocated_memory()
        print("processed",i+len(y),sec,mem,flush=True)
        if mem>12*2**30 or sec>1200:
            raise RuntimeError("budget")
    save(OUT/"probe.json",dict(rec,seconds=sec))


if __name__=="__main__":
    {"prepare":prepare,"probe":probe}[sys.argv[1]]()
