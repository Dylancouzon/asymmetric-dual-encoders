"""U24. Build screened training residuals and fit fixed sparse semantic factors."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.sparse import csr_matrix
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from directions import norm
from judgments import norm as terms
from omit_input import PARENT
from overlap import index,windows
from prepare import REV,sha,ROOT
from rank_loss import compact_design
from rule_scores import models
from rules import predict,flatten
from words import FIT,DIGEST
from word_repeat import digest

OUT = ROOT/"roles"
CACHE = Path("work/enc/trainq-349777-fp16-3f56966d805c")
EXPECTED = "ee6cbe9b72b8751fb563d34eaab07f5c7399ea5b5a04ac92e6a7b6076ead75b0"


def compact():
    if digest(PARENT)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]:
        raise ValueError("compact parent")
    tok = Tokenizer.from_file(str(PARENT/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    q = load_file(PARENT/"model.safetensors")
    return tok,q["embeddings"]*q["weights"][:,None]


def source():
    p = CACHE/"combined.f16"
    m = json.loads((CACHE/"meta.json").read_text())
    f = json.loads((CACHE/"shards.json").read_text())
    expected = f["combined"]
    if (sha(FIT)!=DIGEST or sha(p)!=EXPECTED or expected["sha256"]!=EXPECTED or expected["trusted_on_first_use"]
        or expected["n_rows"]!=349777 or expected["dim"]!=1024 or expected["bytes"]!=p.stat().st_size
        or expected["from_shard_sha256"]!=[s["sha256"] for _,s in sorted(f["shards"].items())]
        or any(s["trusted_on_first_use"] for s in f["shards"].values())
        or m["prefix"]!="Instruct: Given a web search query, retrieve relevant passages that answer the query.\nQuery: "
        or m["revision"]!=REV or m["model"]!="NovaSearch/stella_en_400M_v5" or m["pooling"]!="mean-l2"
        or m["store_dtype"]!="fp16" or m["post_dense"]!="2_Dense_1024" or m["max_length"]!=512):
        raise ValueError("training cache")
    texts = json.loads(FIT.read_text())
    h = hashlib.sha256()
    for text in texts:
        h.update(text.encode("utf-8","surrogatepass")+b"\0")
    if m["corpus_sha256"]!=h.hexdigest() or len(texts)!=349777:
        raise ValueError("order")
    return texts,np.memmap(p,dtype="f2",mode="r",shape=(len(texts),1024))


def screen():
    OUT.mkdir(exist_ok=False)
    texts,target = source()
    meta = dict(source=DIGEST,cache=EXPECTED,meta=sha(CACHE/"meta.json"),shards=sha(CACHE/"shards.json"),
                scripts={k:sha("m24/"+k+".py") for k in ("role_inputs","overlap","judgments","words","rank_loss","rules","rule_scores")},
                u14=sha("m24/u14.json"),u7=sha("m24/u7.json"),u19=sha("m24/u19.json"))
    ref,trees,_,_ = models()
    if ref!=json.loads(Path("m24/u7.json").read_text())["training"]:
        raise ValueError("U7")
    tok,questions,short,long,_,bags = index()
    banned = short|long
    vocab,w = compact()
    n = json.loads(Path("m24/u14.json").read_text())["word_inputs"]["kept"]
    residual = np.lib.format.open_memmap(OUT/"residual.npy","w+","f",shape=(n,1024))
    keep,ids,lengths = [],[],[]
    start = time.monotonic()
    for i in range(0,len(texts),4096):
        batch = texts[i:i+4096]
        original,take = [],[]
        for j,(s,e) in enumerate(zip(batch,tok.encode_batch_fast(batch),strict=True)):
            v = terms(s)
            if v in questions or windows(v,4)&banned or tuple(sorted(e.ids)) in bags:
                continue
            original.append(e.ids)
            take.append(i+j)
        rows = [e.ids for e in vocab.encode_batch_fast([texts[k] for k in take])]
        if not rows:
            continue
        x = compact_design(rows,len(w))
        model = norm(norm(x@w)+predict(trees["correction"],*flatten(original)))
        y = target[take].astype("f")
        np.testing.assert_allclose(np.linalg.norm(y,axis=1),1,atol=.001)
        residual[len(keep):len(keep)+len(take)] = norm(y)-model
        keep.extend(take)
        ids.extend(t for row in rows for t in row[1:-1])
        lengths.extend(len(row)-2 for row in rows)
        if i%65536==0:
            print("screened",i+len(batch),len(keep),time.monotonic()-start,flush=True)
    if len(keep)!=n or n!=307244:
        raise ValueError("screen")
    residual.flush()
    with (OUT/"bags.npz").open("xb") as f:
        np.savez(f,keep=np.array(keep,"i4"),ids=np.array(ids,"i4"),ptr=np.cumsum([0]+lengths,dtype="i4"))
    meta.update(n=n,bags=sha(OUT/"bags.npz"),residual=sha(OUT/"residual.npy"))
    with (OUT/"source.json").open("x") as f:
        json.dump(meta,f,indent=2)
    print("screen complete",len(keep),time.monotonic()-start,flush=True)


def training():
    info = json.loads((OUT/"source.json").read_text())
    if (info["u7"]!=sha("m24/u7.json") or info["u19"]!=sha("m24/u19.json") or info["u14"]!=sha("m24/u14.json")
        or any(sha(f"m24/{k}.py")!=v for k,v in info["scripts"].items())
        or info["residual"]!=sha(OUT/"residual.npy") or info["bags"]!=sha(OUT/"bags.npz")):
        raise ValueError("changed training inputs")
    with np.load(OUT/"bags.npz") as f:
        ids,ptr = f["ids"],f["ptr"]
    rows = [ids[i:j].tolist() for i,j in zip(ptr,ptr[1:])]
    return rows,np.load(OUT/"residual.npy",mmap_mode="r"),info


def sparse(rows,markers,dims,values):
    gate = {k:i for i,k in enumerate(markers)}
    ix,word,scale,ptr = [],[],[],[0]
    for row in rows:
        for side in (0,1):
            pos = None
            for i,t in enumerate(row[::-1] if side else row):
                if t in gate:
                    pos = i
                    marker = gate[t]+side*32
                elif pos is not None:
                    ix.append(marker*128)
                    scale.append(((i-pos)*len(row))**-.5)
                    word.append(t)
        ptr.append(len(ix)*8)
    i = np.array(word,dtype="i4")
    cols = dims[i]+np.array(ix,dtype="i4")[:,None]
    data = values[i]*np.array(scale,dtype="f")[:,None]
    x = csr_matrix((data.ravel(),cols.ravel(),ptr),shape=(len(rows),8192))
    x.sum_duplicates()
    return x


def direct(row,markers,dims,values):
    out = np.zeros((2,32,128))
    for i,t in enumerate(row):
        if t in markers:
            continue
        for side,j in enumerate([-1,1]):
            for d in range(1,len(row)):
                k = i+d*j
                if not 0<=k<len(row):
                    break
                if row[k] in markers:
                    out[side,markers.index(row[k]),dims[t]] += values[t]/np.sqrt(len(row)*d)
                    break
    return out.ravel()


def stats():
    rows,y,meta = training()
    tok,w = compact()
    start = time.monotonic()
    counts = Counter(k for row in rows for k in row)
    markers = [k for k in sorted(counts,key=lambda k:(-counts[k],k)) if tok.id_to_token(k).isalpha()][:32]
    x = norm(w)
    x -= x[999:].mean(0)
    _,basis = np.linalg.eigh(x[999:].T@x[999:])
    codes = x@basis[:,-128:]
    dims = np.argsort(-np.abs(codes),axis=1,kind="stable")[:,:8].copy().astype("i4")
    values = norm(np.take_along_axis(codes,dims,axis=1))
    checks = rows[:64]+[[],markers,markers[:1]*2+[0],list(reversed(rows[0]))]
    actual = sparse(checks,markers,dims,values).toarray()
    for a,row in zip(actual,checks,strict=True):
        np.testing.assert_allclose(a,direct(row,markers,dims,values),atol=2.e-6)
    with (OUT/"codes.npz").open("xb") as f:
        np.savez(f,dims=dims,values=values,markers=markers)
    print("code checks",len(checks),time.monotonic()-start,flush=True)
    gram = np.zeros((8192,8192),"d")
    rhs = np.zeros((8192,1024),"d")
    n = 0
    for i in range(0,len(rows),32768):
        a = sparse(rows[i:i+32768],markers,dims,values).astype("d")
        if i==0:
            b = a[:256].toarray()
            np.testing.assert_allclose((a[:256].T@a[:256]).toarray(),b.T@b,atol=1.e-8)
        gram += (a.T@a).toarray()
        rhs += a.T@y[i:i+32768]
        n += a.nnz
        print("stats",i+a.shape[0],n,time.monotonic()-start,flush=True)
    with (OUT/"stats.npz").open("xb") as f:
        np.savez_compressed(f,gram=gram,rhs=rhs)
    with (OUT/"role_job.json").open("x") as f:
        json.dump(dict(n=len(rows),inputs=meta,nnz=n,codes=sha(OUT/"codes.npz"),
                       worker=sha("m24/role_fit.py"),stats=sha(OUT/"stats.npz")),f,indent=2)


if __name__=="__main__":
    for key in sys.argv[1:]:
        {"screen":screen,"stats":stats}[key]()
