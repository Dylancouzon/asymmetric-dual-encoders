"""U42. Rebuild from released v1 and English Wikipedia title counts only."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import numpy as np

V1 = "d06c1cc2b0cbf77be922459bfffe063873e69a3b"
STELLA = "ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20"
BASE = Path.home()/".cache/huggingface/hub/models--DylanCouzon--zero-query-encoder-v1/snapshots"/V1
MODELS = {"model.safetensors":"fa798c355d9bc602f8314d7ca411c27467787cee19ad15e25390c2f9aaec37d0",
          "tokenizer.json":"997eaeff157a7d4db899b8f2278ad3db6e323e609ae956b9c5035550f581eeee"}
OUT = Path("work/m24/public_words")
DUMP = Path("work/m24/titles/enwiki-20261201-all-titles-in-ns0.gz")
URL = "https://dumps.wikimedia.org/enwiki/20261201/"+DUMP.name
PIN = "c35cbf711e062693ca31aa3a7802b0dac4a8b68d9865ca78cb069307ae141faf"
N = 30522
M = 262143
PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query.\nQuery: "


def sha(p):
    with open(p,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(path,value):
    with path.open("x") as f:
        json.dump(value,f,indent=2,allow_nan=False)


def tokenizer(base=BASE):
    from tokenizers import Tokenizer
    if any(sha(base/k)!=v for k,v in MODELS.items()):
        raise ValueError("v1")
    tok = Tokenizer.from_file(str(base/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    if tok.get_vocab_size()!=N or tok.encode("").ids!=[101,102]:
        raise ValueError("specials")
    return tok


def prepare():
    if sha(DUMP)!=PIN:
        raise ValueError("dump")
    tok = tokenizer()
    vocab = tok.get_vocab()
    old = sorted(i for t,i in vocab.items() if i>=999 and t.isascii() and t.isalpha())
    if len(old)!=21745 or (len(old)+M)%4:
        raise ValueError("lexical vocabulary")
    start = time.monotonic()
    counts = Counter()
    regex = re.compile(r"[^\W_]+")
    with gzip.open(DUMP,"rt",encoding="utf-8") as f:
        if next(f)!="page_title\n":
            raise ValueError("header")
        for i,line in enumerate(f,1):
            for t in regex.findall(line):
                if t.isascii() and t.isalpha() and len(t)<=32:
                    counts[t.lower()] += 1
            if i in (100000,500000) or i%5000000==0:
                print("processed",i,len(counts),time.monotonic()-start,flush=True)
    todo = sorted((k for k in counts if len(k)>=4 and k not in vocab),key=lambda k:(-counts[k],k))
    rows = []
    extra = []
    for start_idx in range(0,len(todo),8192):
        group = todo[start_idx:start_idx+8192]
        for t,e in zip(group,tok.encode_batch_fast(group),strict=True):
            ids = e.ids[1:-1]
            if not (2<=len(ids)<=32) or 100 in ids or tok.decode(ids)!=t:
                continue
            rows.append(ids)
            extra.append(t)
            if len(rows)==M:
                break
        if len(rows)==M:
            break
    if len(rows)!=M or len(set(map(tuple,rows)))!=M:
        raise ValueError("count")
    labels = [tok.id_to_token(k) for k in old]+extra
    selected = np.array([counts[k] for k in labels],"i8")
    idx = np.r_[old,np.arange(N,N+M)].astype("i4")
    OUT.mkdir(exist_ok=False)
    with (OUT/"lexicon.npz").open("xb") as f:
        np.savez(f,idx=idx,counts=selected,ids=np.concatenate(rows).astype("i4"),
                 ptr=np.cumsum([0]+list(map(len,rows)),dtype="i4"))
    h = hashlib.sha256()
    for t,count in zip(labels,selected,strict=True):
        h.update(f"{t}\t{count}\n".encode())
    meta = dict(script=sha(__file__),base="Qdrant/constella-zero",v1=V1,files=MODELS,dump=PIN,url=URL,
                attribution="English Wikipedia contributors. Main namespace titles reduced to unigram frequencies.",
                license="https://creativecommons.org/licenses/by-sa/4.0/",titles=i,total=len(counts),
                added=M,original=len(old),min_count=int(selected[-1]),tokens=h.hexdigest(),
                lexicon=sha(OUT/"lexicon.npz"),numpy=np.__version__)
    save(OUT/"input.json",meta)
    print("done",i,len(labels),int(selected[-1]),time.monotonic()-start,flush=True)


def inventory():
    m = read(OUT/"input.json")
    if (m["script"]!=sha(__file__) or m["v1"]!=V1 or m["files"]!=MODELS or m["dump"]!=PIN
        or m["added"]!=M or m["lexicon"]!=sha(OUT/"lexicon.npz")):
        raise ValueError("inventory")
    with np.load(OUT/"lexicon.npz") as f:
        idx,counts,ptr,ids = f["idx"],f["counts"],f["ptr"],f["ids"]
    if (len(ptr)!=M+1 or ptr[-1]!=len(ids) or ptr[0] or ids.min()<999 or ids.max()>=N
        or np.diff(ptr).min()<2 or np.diff(ptr).max()>32 or len(idx)!=len(counts)
        or np.diff(idx).min()<1 or not np.array_equal(idx[-M:],np.arange(N,N+M))):
        raise ValueError("shape")
    return idx,counts,ptr,ids


def probe():
    from dict_worker import teacher
    idx,counts,ptr,ids = inventory()
    tok = tokenizer()
    rows = [[k] for k in range(N)]+[ids[a:b].tolist() for a,b in zip(ptr,ptr[1:])]
    key = hashlib.sha256()
    for k,c in zip(idx,counts,strict=True):
        t = tok.decode(rows[k])
        if not t.isalpha() or not t.isascii() or tok.encode(t).ids!=[101,*rows[k],102]:
            raise ValueError("expansion")
        key.update(f"{t}\t{c}\n".encode())
    if key.hexdigest()!=read(OUT/"input.json")["tokens"]:
        raise ValueError("reproduction")
    encode,t,torch = teacher()
    official,_ = t.load_teacher(dtype=torch.float16)
    if (t.DEVICE!="mps" or t.TEACHER_REV!=STELLA or t.SPEC.pooling!="mean" or t.QUERY_PREFIX!=PROMPT
        or any(official.convert_ids_to_tokens(k)!=tok.id_to_token(k) for k in range(N))):
        raise ValueError("teacher or tokenizer")
    job = dict(input=sha(OUT/"input.json"),script=sha(__file__),helper=sha("m24/dict_worker.py"),
               teacher={k:sha("m7src/"+k+".py") for k in ("teacher","encoders","_paths")},
               revision=STELLA,prefix=PROMPT,torch=torch.__version__,numpy=np.__version__)
    job_id = hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()
    start = time.monotonic()
    def guard(tag,n):
        mem = torch.mps.driver_allocated_memory()
        dt = time.monotonic()-start
        print(tag,n,dt,mem,flush=True)
        if mem>11*2**30 or dt>1710:
            raise ValueError("budget")
    test = np.linspace(N,len(rows)-1,512,dtype=int)
    a = encode([rows[k] for k in test[:32]])
    guard("check",32)
    b = encode([rows[k] for k in test])
    guard("check",512)
    agree = float((a*b[:32]).sum(1).min())
    if agree<.999:
        raise ValueError("batch")
    y = np.empty((len(rows),1024),"f")
    order = np.argsort(list(map(len,rows)),kind="stable")
    parts = []
    for i in range(0,len(rows),8192):
        keys = order[i:i+8192]
        p = OUT/f"isolation{i}.npy"
        stamp = p.with_suffix(".json")
        if not stamp.exists():
            with p.open("xb") as f:
                np.save(f,encode([rows[k] for k in keys]))
            save(stamp,[job_id,sha(p)])
        if read(stamp)!=[job_id,sha(p)]:
            raise ValueError("checkpoint")
        y[keys] = np.load(p)
        parts.append(sha(p))
        guard("probe",i+len(keys))
    np.testing.assert_allclose(np.linalg.norm(y,axis=1),1.,atol=1.e-5)
    aligned = float((y[test]*b).sum(1).min())
    if aligned<.999:
        raise ValueError("order")
    with (OUT/"isolated.npy").open("xb") as f:
        np.save(f,y)
    save(OUT/"probe.json",dict(job=job,job_id=job_id,parts=parts,agreement=agree,aligned=aligned,
                               out=sha(OUT/"isolated.npy"),seconds=time.monotonic()-start))


if __name__=="__main__":
    {"prepare":prepare,"probe":probe}[sys.argv[1]]()
