"""T2. Only public synthetic documents and two unlabeled query matrices on the Studio."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import pyarrow
import pyarrow.parquet as pq
import transfer_docs as base
from transfer_docs import validate,sha,read,write,checkpoint,PINS,REV,STEP

DATA = Path("work/m24/enterprise")
DOC = DATA/"documents.parquet"
DOCUMENTS = "6b0747bf160af9427b12101537d53056ac592ada9831c1a98ae01fa50a8d2a9f"
TEACHER = "bdf8f413a0c9f1477ba6a41500f90ef21665bea7c82249fae3e968ac80275dc6"
VERSION = "25.0.1"


def digest(values):
    return hashlib.sha256(json.dumps(values,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


COLLISIONS = {
    "2391460459fe8f4bf7055823ff8e36b02375f5b3e6aa85fcc02336e00d024707",
    "560d73a52d855be7dc1ecadcd536b2d7b69f6892f533e968b7ac650fe43e8f11",
    "91f150cb0ac3ebba59694ad3381a7856d640cdca743cc7fd73242ed56c55dd2b",
    "b88e276244899b273a2c855e7b77d6ec74303db8772fa526bd2f80c9f726b0a4",
}


def doc_ids(path,bounds=False):
    if sha(path)!=DOCUMENTS or pyarrow.__version__!=VERSION:
        raise ValueError("document source")
    raw = pq.read_table(path,columns=["doc_id"],use_threads=False)["doc_id"].to_pylist()
    if bounds:
        collisions = {digest(k):v for k,v in Counter(raw).items() if v>1}
        if len(raw)!=511962 or collisions!=dict.fromkeys(COLLISIONS,2):
            raise ValueError("unexpected collisions")
    elif len(set(raw))!=len(raw):
        raise ValueError("document identity")
    if (not all(isinstance(s,str) and s.strip() for s in raw)
        or not 500000<=len(raw)<1000000):
        raise ValueError("document identity")
    return raw


def batches(path,ids):
    data = pq.ParquetFile(path)
    offset = 0
    for b in data.iter_batches(batch_size=STEP,columns=["doc_id","title","content"],use_threads=False):
        cur = b.to_pydict()
        if cur["doc_id"]!=ids[offset:offset+len(b)] or len(b)!=min(STEP,len(ids)-offset):
            raise ValueError("row alignment")
        texts = []
        for title,text in zip(cur["title"],cur["content"],strict=True):
            if not all(k is None or isinstance(k,str) for k in (title,text)):
                raise ValueError("document text type")
            texts.append(" ".join(k.strip() for k in (title,text) if k and k.strip()))
        yield offset,texts
        offset+=len(b)
    if offset!=len(ids):
        raise ValueError("incomplete documents")


def inputs(ids):
    return dict(source=DOCUMENTS,teacher=TEACHER,revision=REV,code=sha(__file__),base=sha(base.__file__),
                ids=digest(ids),n=len(ids),machine="studio",step=STEP,pyarrow=VERSION)


def teacher():
    os.environ.update(HF_HUB_OFFLINE="1",M7_DEVICE="mps",M7_ENCODER="stella-400M-v5")
    sys.path.insert(0,"m7src")
    if sha(PINS)!=TEACHER:
        raise ValueError("pins")
    for k in ("HF_HUB_CACHE","HUGGINGFACE_HUB_CACHE","TRANSFORMERS_CACHE","PYTORCH_TRANSFORMERS_CACHE",
              "PYTORCH_PRETRAINED_BERT_CACHE","HF_MODULES_CACHE"):
        if k in os.environ:
            raise ValueError(("cache override",k))
    root = Path(os.environ["HF_HOME"])/"hub/models--NovaSearch--stella_en_400M_v5/snapshots"/REV
    pins = read(PINS)
    for k,path in (("encoder",root),("code",Path("m7src"))):
        for f,h in pins[k].items():
            if sha(path/f)!=h:
                raise ValueError(("dependency",f))
    import teacher as t
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers.utils.hub import cached_file
    for f in pins["encoder"]:
        fn = hf_hub_download if f.startswith("2_Dense_1024/") else cached_file
        if not Path(fn(t.TEACHER,f,revision=REV,local_files_only=True)).samefile(root/f):
            raise ValueError("teacher path")
    if (t.TEACHER_REV!=REV or t.DOC_PREFIX or t.DEVICE!="mps" or t.SPEC.post_dense!="2_Dense_1024"
        or t.SPEC.pooling!="mean" or torch.__version__!="2.8.0" or transformers.__version__!="4.57.6"):
        raise ValueError("encoder")
    torch.set_num_threads(15)
    return t,torch


def guard(start,limit,torch=None):
    load = os.getloadavg()[0]
    mem = 0 if torch is None else torch.mps.driver_allocated_memory()/2**30
    disk = shutil.disk_usage(".").free/2**30
    if load>26 or mem>40 or disk<50 or time.monotonic()-start>limit:
        raise RuntimeError(("resource guard",load,mem,disk))
    return [round(k,2) for k in (time.monotonic()-start,load,mem,disk)]


def seal(path,values,seconds):
    if path.exists():
        previous = read(path)
        if previous.pop("seconds")<=0 or previous!=values:
            raise ValueError("changed index")
    else:
        write(path,dict(values,seconds=seconds))


def encode(smoke,bounds=False):
    start = time.monotonic()
    guard(start,10800)
    ids = doc_ids(DOC,bounds)
    spec = inputs(ids)
    t,torch = teacher()
    path = DATA/"parts"
    path.mkdir(exist_ok=True)
    tokens,_ = t.load_teacher(dtype=torch.float16)
    def embed(texts):
        guard(start,10800,torch)
        return t.encode(texts,prefix="",max_length=512,dtype=torch.float16,batch_tokens=4096)
    hashes = []
    empty,over,total = 0,0,0
    for i,text in batches(DOC,ids):
        h = digest(text)
        target = path/f"{i}.npy"
        if not i:
            small = embed(text[:32])
            validate(small,32)
            print("32",len(ids),guard(start,10800,torch),flush=True)
        x = checkpoint(target,[spec,i,h],lambda:embed(text),len(text))
        if not i:
            agreement = float((small*x[:32]).sum(1).min())
            if agreement<=.999:
                raise ValueError("batch alignment")
            np.testing.assert_array_equal(x,checkpoint(target,[spec,i,h],None,len(text)))
        hashes.append([h,sha(target)])
        empty+=sum(not s for s in text)
        lengths = [len(k) for k in tokens(text,truncation=True,max_length=513,add_special_tokens=True)["input_ids"]]
        over+=sum(k>512 for k in lengths)
        total+=sum(min(k,512) for k in lengths)
        stats = guard(start,10800,torch)
        if i<2*STEP or (i+STEP)%(16*STEP)==0 or i+STEP>=len(ids):
            print("documents",i+len(text),len(ids),stats,"truncated",over,flush=True)
        if smoke and i==STEP:
            return
    seal(DATA/"index.json",dict(spec=spec,agreement=agreement,blank=empty,truncated=over,tokens=total,
                               shards=hashes),time.monotonic()-start)
    print("finished",sha(DATA/"index.json"),flush=True)


def top(q,d):
    """Independent exhaustive scans in float64, with high accuracy resolution near cutoff."""
    ranks = []
    for i in range(0,len(q),16):
        rows = q[i:i+16].astype("d")
        a = rows@d.T
        b = np.einsum("ij,kj->ik",rows,d,optimize=False)
        if not np.max(np.abs(a-b))<1.e-11:
            raise ValueError("float64 disagreement")
        for x,y,v in zip(a,b,rows,strict=True):
            cutoff = min(np.partition(x,-10)[-10],np.partition(y,-10)[-10])-1.e-10
            active = np.where((x>=cutoff)|(y>=cutoff))[0]
            for k in active:
                x[k] = y[k] = math.fsum(v*d[k])
            ordered = np.argsort(-x,kind="stable")[:10]
            np.testing.assert_array_equal(ordered,sorted(active.tolist(),key=lambda k:(-y[k],k))[:10])
            ranks.append(ordered)
    return np.asarray(ranks,"i4")


def search(expected,bounds=False):
    start = time.monotonic()
    ids = doc_ids(DOC,bounds)
    job = DATA/"vectors.npy"
    rec = read(DATA/"index.json")
    if (rec["spec"]!=inputs(ids) or sha(job)!=expected or (DATA/"ranking.json").exists()
        or len(rec["shards"])!=(len(ids)+STEP-1)//STEP):
        raise ValueError("inputs")
    q = np.load(job)
    if q.ndim!=3 or q.shape[0]!=2 or not 0<q.shape[1]<=500:
        raise ValueError("queries")
    for part in q:
        validate(part,q.shape[1])
    guard(start,1800)
    d = np.empty((len(ids),1024),"d")
    order = np.argsort(ids,kind="stable")
    dest = np.argsort(order)
    for i,text in batches(DOC,ids):
        h,s = rec["shards"][i//STEP]
        p = DATA/"parts"/f"{i}.npy"
        if h!=digest(text) or s!=sha(p):
            raise ValueError("document receipt")
        d[dest[i:i+len(text)]] = checkpoint(p,[rec["spec"],i,h],None,len(text))
    print("loaded",len(ids),guard(start,1800),flush=True)
    output = []
    for arr in q:
        chunks = []
        for i in range(0,len(arr),64):
            chunks.append(top(arr[i:i+64],d))
            print("searched",i+len(chunks[-1]),guard(start,1800),flush=True)
        output.append(np.vstack(chunks))
    write(DATA/"top.npy",np.stack(output))
    write(DATA/"ranking.json",dict(spec=rec["spec"],queries=expected,sha=sha(DATA/"top.npy"),
          index=sha(DATA/"index.json"),ids=digest(sorted(ids)),seconds=time.monotonic()-start))
    print("complete",sha(DATA/"ranking.json"),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:] in (["bounds-smoke"],["bounds-run"]):
        encode(sys.argv[1]=="bounds-smoke",True)
    elif len(sys.argv)==3 and sys.argv[1]=="bounds-rank":
        search(sys.argv[2],True)
    elif sys.argv[1:] in (["smoke"],["run"]):
        encode(sys.argv[1]=="smoke")
    elif len(sys.argv)==3 and sys.argv[1]=="rank":
        search(sys.argv[2])
    else:
        raise SystemExit("smoke | run | rank DIGEST")
