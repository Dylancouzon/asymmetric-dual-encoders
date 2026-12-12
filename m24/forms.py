"""U48. Generated spellings and independent title counts. No evaluation vocabulary."""
from collections import Counter
import gzip
import hashlib
import itertools
from pathlib import Path
import re
import string
import sys
import time
import numpy as np
from public_words import OUT as TABLE,DUMP,PIN,STELLA,PROMPT,N,inventory,tokenizer,sha,save,read
from quad import OUT as PARENT,checkpoint,versions
from dict_worker import teacher

OUT = TABLE.parent/"forms"
ARMS = ("short","mixed","alphabetic","derived")


def forms(word):
    y = word.endswith("y") and word[-2] not in "aeiou"
    if y:
        yield word[:-1]+"ies"
    elif word.endswith(("s","x","z","ch","sh")):
        yield word+"es"
    else:
        yield word+"s"
    yield (word[:-1] if word.endswith("e") and not word.endswith("ee") else word)+"ing"
    yield word[:-1]+"ied" if y else word+("d" if word.endswith("e") else "ed")
    for s in ("er","ly","ers","able","ness","less","ation","al","ity","ism","ist"):
        root = word[:-1]+"i" if y and s in {"er","ers","ly","ness"} else word
        if s[0] in "aeiou" and root.endswith("e"):
            root = root[:-1]
        yield root+s
    for s in ("un","re","non","pre","mis","anti","over","under"):
        yield s+word


def prepare():
    start = time.monotonic()
    if sha(DUMP)!=PIN:
        raise ValueError("export")
    tok = tokenizer()
    idx,counts,ptr,ids = inventory()
    original = [[i] for i in range(N)]+[ids[a:b].tolist() for a,b in zip(ptr,ptr[1:])]
    words = tok.decode_batch([original[k] for k in idx])
    stems = sorted(zip(words,counts),key=lambda t:(-t[1],t[0]))
    known = set(words)|set(tok.get_vocab())
    del original
    vocab = Counter()
    regex = re.compile(r"[^\W_]+")
    with gzip.open(DUMP,"rt",encoding="utf-8") as f:
        if next(f)!="page_title\n":
            raise ValueError("header")
        for j,line in enumerate(f,1):
            for s in regex.findall(line):
                if s.isascii() and s.isalnum() and 2<=len(s)<=32:
                    vocab[s.lower()] += 1
            if j in (100000,500000) or j%5000000==0:
                print("titles",j,time.monotonic()-start,flush=True)
    if j!=read(TABLE/"input.json")["titles"]:
        raise ValueError("title count")
    rows,cat = [],[]
    info = {}
    def append(tag,stream,limit=None):
        before = len(rows)
        digest = hashlib.sha256()
        stream = iter(stream)
        while True:
            tokens = list(itertools.islice(stream,8192))
            if not tokens:
                break
            tokens = list(dict.fromkeys(s for s in tokens if s not in known and len(s)<=32))
            for s,e in zip(tokens,tok.encode_batch_fast(tokens),strict=True):
                x = e.ids[1:-1]
                if not 2<=len(x)<=32 or 100 in x or tok.decode(x)!=s:
                    continue
                known.add(s)
                rows.append(x)
                cat.append(ARMS.index(tag))
                digest.update((s+"\n").encode())
                if len(rows)-before==limit:
                    break
            if len(rows)-before==limit:
                break
        num = len(rows)-before
        if tag in ("alphabetic","derived") and num!=limit:
            raise ValueError("size")
        info[tag] = dict(n=num,digest=digest.hexdigest())
        print(tag,num,time.monotonic()-start,flush=True)
    def short():
        for size in (2,3):
            for group in itertools.product(string.ascii_lowercase+string.digits,repeat=size):
                yield "".join(group)
        for i in range(10000):
            yield f"{i:04d}"
    append("short",short())
    def ranked(alpha):
        return sorted((s for s in vocab if s.isalpha()==alpha and s not in known),key=lambda s:(-vocab[s],s))
    append("mixed",ranked(False),65536)
    append("alphabetic",ranked(True),131072)
    append("derived",(s for root,_ in stems if len(root)>=3 for s in forms(root)),131072)
    if len(set(map(tuple,rows)))!=len(rows) or time.monotonic()-start>480:
        raise ValueError("duplicate or budget")
    OUT.mkdir(exist_ok=False)
    path = OUT/"terms.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,ids=np.concatenate(rows).astype("i4"),ptr=np.cumsum([0]+list(map(len,rows)),dtype="i4"),
                            cat=np.array(cat,"i1"))
    save(OUT/"job.json",dict(script=sha(__file__),helper=sha("m24/public_words.py"),base=sha(TABLE/"table.json"),
          parent=sha(PARENT/"models.json"),dump=PIN,n=len(rows),sets=info,data=sha(path),numpy=np.__version__,
          teacher=versions(),encode=sha("m24/dict_worker.py"),checkpoint=sha("m24/quad.py"),
          seconds=time.monotonic()-start))


def inputs():
    path = OUT/"terms.npz"
    job = read(OUT/"job.json")
    if (job["script"]!=sha(__file__) or job["helper"]!=sha("m24/public_words.py") or job["dump"]!=PIN
        or job["base"]!=sha(TABLE/"table.json") or job["parent"]!=sha(PARENT/"models.json")
        or job["teacher"]!=versions() or job["encode"]!=sha("m24/dict_worker.py")
        or job["data"]!=sha(path) or job["checkpoint"]!=sha("m24/quad.py")):
        raise ValueError("job")
    with np.load(path) as f:
        ptr,ids,cat = f["ptr"],f["ids"],f["cat"]
    if (len(ptr)!=job["n"]+1 or ptr[0] or ptr[-1]!=len(ids) or np.diff(ptr).min()<2 or ids.min()<999
        or ids.max()>=N or np.diff(cat).min()<0 or np.bincount(cat).tolist()!=[job["sets"][k]["n"] for k in ARMS]):
        raise ValueError("terms")
    return job,ptr,ids,cat


def probe():
    job,ptr,ids,_ = inputs()
    rows = [ids[a:b].tolist() for a,b in zip(ptr,ptr[1:])]
    order = np.argsort(np.diff(ptr),kind="stable")
    encode,t,torch = teacher()
    if (t.DEVICE!="mps" or t.TEACHER_REV!=STELLA or t.SPEC.pooling!="mean" or t.QUERY_PREFIX!=PROMPT):
        raise ValueError("teacher")
    start = time.monotonic()
    def guard(tag,n):
        mem = torch.mps.driver_allocated_memory()
        dt = time.monotonic()-start
        print(tag,n,dt,mem,flush=True)
        if dt>1920 or mem>11*2**30:
            raise ValueError("budget")
    test = np.linspace(0,len(rows)-1,512,dtype=int)
    a = encode([rows[k] for k in test[:32]])
    guard("check",32)
    b = encode([rows[k] for k in test])
    guard("check",512)
    rec = dict(job=sha(OUT/"job.json"),teacher=STELLA,prefix=PROMPT,torch=torch.__version__,parts=[])
    root = OUT/"session.json"
    if not root.exists():
        save(root,rec)
    if read(root)!=rec:
        raise ValueError("session")
    check = np.empty_like(b)
    used = np.zeros(len(b),bool)
    for i in range(0,len(rows),8192):
        keys = order[i:i+8192]
        y,h = checkpoint(OUT,i//8192,sha(root),lambda:encode([rows[k] for k in keys]))
        idx,j,k = np.intersect1d(test,keys,return_indices=True)
        check[j] = y[k]
        used[j] = True
        rec["parts"].append(h)
        guard("processed",i+len(keys))
    rec["agreement"] = min(float((a*b[:32]).sum(1).min()),float((check*b).sum(1).min()))
    if not used.all() or rec["agreement"]<.999:
        raise ValueError("order")
    rec["seconds"] = time.monotonic()-start
    save(OUT/"receipt.json",rec)


if __name__=="__main__":
    {"prepare":prepare,"probe":probe}[sys.argv[1]]()
