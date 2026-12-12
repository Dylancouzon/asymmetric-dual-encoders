"""U52. Independent recount. Only the next alphabetic title words."""
from collections import Counter
import gzip
import hashlib
import re
import sys
import time
import numpy as np
import forms
from public_words import DUMP,PIN,tokenizer,inventory,read,save,sha,M,N,OUT as TABLE

OUT = TABLE.parent/"tail_forms"
BLOCK = 131072
SIZE = 3*BLOCK
NAMES = ("third","two_thirds","all")
form_inputs = forms.inputs


def prepare():
    start = time.monotonic()
    if sha(DUMP)!=PIN:
        raise ValueError("export")
    tok = tokenizer()
    _,_,p,k = inventory()
    _,ptr,ids,cat = form_inputs()
    taken = set(tok.get_vocab())
    taken.update(tok.decode_batch([k[a:b].tolist() for a,b in zip(p,p[1:])]))
    taken.update(tok.decode_batch([ids[a:b].tolist() for a,b,t in zip(ptr,ptr[1:],cat) if t<3]))
    regex = re.compile(r"[^\W_]+")
    counts = Counter()
    with gzip.open(DUMP,"rt",encoding="utf-8") as f:
        if next(f)!="page_title\n":
            raise ValueError("header")
        for j,line in enumerate(f,1):
            for s in regex.findall(line):
                if 4<=len(s)<=32 and s.isascii() and s.isalpha():
                    counts[s.lower()] += 1
            if j in (100000,500000) or j%5000000==0:
                print("titles",j,time.monotonic()-start,flush=True)
    if j!=read(TABLE/"input.json")["titles"]:
        raise ValueError("count")
    eligible = sorted((s for s in counts if s not in taken),key=lambda s:(-counts[s],s))
    rows = []
    cutoffs = []
    key = hashlib.sha256()
    for i in range(0,len(eligible),8192):
        part = eligible[i:i+8192]
        for name,e in zip(part,tok.encode_batch_fast(part),strict=True):
            x = e.ids[1:-1]
            if len(x)<2 or 100 in x or tok.decode(x)!=name:
                continue
            rows.append(x)
            key.update((name+"\n").encode())
            if len(rows)%BLOCK==0:
                cutoffs.append(counts[name])
            if len(rows)==SIZE:
                break
        if len(rows)==SIZE:
            break
    if len(rows)!=SIZE or len(set(map(tuple,rows)))!=SIZE or time.monotonic()-start>180:
        raise ValueError("set")
    OUT.mkdir(exist_ok=False)
    path = OUT/"terms.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,ids=np.concatenate(rows).astype("i4"),ptr=np.cumsum([0]+list(map(len,rows)),dtype="i4"),
                            cat=np.repeat(np.arange(3,dtype="i1"),BLOCK))
    save(OUT/"job.json",dict(script=sha(__file__),parent=sha(forms.OUT/"job.json"),table=sha(TABLE/"table.json"),
         helper=sha("m24/forms.py"),compiler=sha("m24/forms_fit.py"),teacher=forms.versions(),dump=PIN,data=sha(path),
         encode=sha("m24/dict_worker.py"),checkpoint=sha("m24/quad.py"),terms=key.hexdigest(),cutoffs=cutoffs,
         n=SIZE,numpy=np.__version__,seconds=time.monotonic()-start))
    print("completed",SIZE,cutoffs,time.monotonic()-start,flush=True)


FORMROOT = forms.OUT


def inputs():
    m = read(OUT/"job.json")
    p = OUT/"terms.npz"
    if (m["script"]!=sha(__file__) or m["parent"]!=sha(FORMROOT/"job.json") or m["table"]!=sha(TABLE/"table.json")
        or m["helper"]!=sha("m24/forms.py") or m["compiler"]!=sha("m24/forms_fit.py") or m["teacher"]!=forms.versions()
        or m["dump"]!=PIN or m["data"]!=sha(p) or m["encode"]!=sha("m24/dict_worker.py")
        or m["checkpoint"]!=sha("m24/quad.py")):
        raise ValueError("inputs")
    with np.load(p) as f:
        ptr,ids,cat = f["ptr"],f["ids"],f["cat"]
    if (len(ptr)!=SIZE+1 or ptr[0] or ptr[-1]!=len(ids) or np.diff(ptr).min()<2 or np.diff(ptr).max()>32
        or ids.min()<999 or ids.max()>=N or not np.array_equal(cat,np.repeat(np.arange(3),BLOCK))):
        raise ValueError("terms")
    return m,ptr,ids,cat


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    elif sys.argv[1]=="probe":
        forms.OUT,forms.inputs = OUT,inputs
        forms.probe()
    elif sys.argv[1]=="train":
        import forms_fit
        forms_fit.OUT,forms_fit.inputs = OUT,inputs
        forms_fit.train()
    else:
        raise ValueError("mode")
