"""U23. Randomized balanced group assignment to estimate token effects on Stella documents."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

SEED = 20261211
TARGET = 32


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def prepare():
    from omit_input import PARENT
    from word_repeat import digest
    from blocks import tokenize
    from universal import ROOT,BASE,TOK
    dest = ROOT/"syn"
    dest.mkdir(exist_ok=False)
    if digest(PARENT)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]:
        raise ValueError("wp64")
    table = json.loads((PARENT/"tokenizer.json").read_text())["model"]["vocab"]
    words = sorted((idx,word) for word,idx in table.items() if idx>=999 and word.isalpha() and word.isascii())
    tok = tokenize()
    wordpieces = [e.ids[1:-1] for e in tok.encode_batch_fast([w for _,w in words])]
    if any(not p or 100 in p or tok.decode(p)!=w for (_,w),p in zip(words,wordpieces,strict=True)):
        raise ValueError("reconstruction")
    ptr = np.cumsum([0]+list(map(len,wordpieces)),dtype="i4")
    with (dest/"vocab.npz").open("xb") as f:
        np.savez_compressed(f,idx=np.asarray([k for k,w in words],dtype="i4"),ptr=ptr,ids=np.concatenate(wordpieces).astype("i4"))
    rec = dict(n=len(words),sha=sha(dest/"vocab.npz"),u19=sha("m24/u19.json"),script=sha(__file__),
               teacher=sha("m7src/teacher.py"),tokenizer=TOK,seed=SEED,passes=TARGET,rev="ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20")
    with (dest/"syn_job.json").open("x") as f:
        json.dump(rec,f)
    print(rec)


def worker():
    sys.path.insert(0,"m7src")
    os.environ.update(M7_DEVICE="mps",M7_ENCODER="stella-400M-v5",HF_HUB_OFFLINE="1")
    import teacher as t
    import torch
    rec = json.loads(Path("syn_job.json").read_text())
    job = sha("syn_job.json")
    if (rec["teacher"]!=sha(t.__file__) or rec["script"]!=sha(__file__) or t.TEACHER_REV!=rec["rev"]
        or t.DOC_PREFIX or t.DEVICE!="mps" or sha("vocab.npz")!=rec["sha"]):
        raise ValueError("worker mismatch")
    with np.load("vocab.npz") as f:
        ids,ptr,idx = f["ids"],f["ptr"],f["idx"]
    n = len(idx)
    if n!=rec["n"] or len(ptr)!=n+1 or not (np.diff(ptr)>0).all() or ptr[-1]!=len(ids):
        raise ValueError("groups")
    count = (n+15)//16
    sizes = np.full(count,n//count,dtype="i4")
    sizes[:n%count]+=1
    if sizes.min()!=15 or sizes.max()!=16:
        raise ValueError("group size")
    start_idx = np.concatenate([[0],sizes.cumsum()])
    pieces = [ids[i:j].tolist() for i,j in zip(ptr,ptr[1:])]
    torch.set_num_threads(15)
    tok,model = t.load_teacher(dtype=torch.float16)
    dense = t.load_post_dense(t.SPEC)
    @torch.no_grad()
    def forward(part):
        width = max(map(len,part))
        if width>510:
            raise ValueError("truncation")
        batch = [[tok.cls_token_id,*row,tok.sep_token_id]+[tok.pad_token_id]*(width-len(row)) for row in part]
        x = torch.tensor(batch,device="mps")
        mask = (x!=tok.pad_token_id).long()
        hidden = model(input_ids=x,attention_mask=mask).last_hidden_state
        return t.pool_project_normalize(hidden,mask,"mean",dense).cpu().numpy()
    def embed(sets):
        order = np.argsort(list(map(len,sets)),kind="stable")
        out = np.empty((len(sets),1024),"f")
        i = 0
        while i<len(order):
            j = i+1
            while j<len(order) and (len(sets[order[j]])+2)*(j-i+1)<=16384 and j-i<1024:
                j+=1
            take = order[i:j]
            out[take] = forward([sets[k] for k in take])
            i = j
        np.testing.assert_allclose(np.linalg.norm(out,axis=1),1,atol=1.e-5)
        return out
    def checkpoint(path,make):
        meta = path.with_suffix(".json")
        if meta.exists():
            if json.loads(meta.read_text())!=dict(job=job,sha=sha(path)):
                raise ValueError("resume")
        else:
            value = make()
            with path.open("xb") as f:
                np.save(f,value)
            meta.write_text(json.dumps(dict(job=job,sha=sha(path))))
        return np.load(path)
    root = Path("syn_cache")
    root.mkdir(exist_ok=True)
    samples = [pieces[i] for i in np.linspace(0,n-1,512,dtype=int)]
    smoke = []
    for batch in (32,512):
        start = time.monotonic()
        v = forward(samples[:batch])
        if batch==32:
            first = v
        else:
            cosine = float((first*v[:32]).sum(1).min())
            if cosine<.999:
                raise ValueError("batch")
        smoke.append(time.monotonic()-start)
        print("smoke",batch,smoke[-1],torch.mps.driver_allocated_memory(),flush=True)
    def guard():
        mem = torch.mps.driver_allocated_memory()
        load = os.getloadavg()[0]
        if mem>40*2**30 or load>26:
            raise RuntimeError("shared resource guard")
        return mem,load
    start = time.monotonic()
    guard()
    isolated = checkpoint(root/"isolated.npy",lambda:embed(pieces))
    print("isolated",n,time.monotonic()-start,*guard(),flush=True)
    sums = np.zeros((n,1024),"f")
    covariance = np.zeros((1024,1024),"d")
    rng = np.random.default_rng(SEED)
    checks = []
    for j in range(TARGET):
        order = rng.permutation(n)
        groups = [order[l:r] for l,r in zip(start_idx,start_idx[1:])]
        sets = [[token for k in g for token in pieces[k]] for g in groups]
        path = root/f"group{j}.npy"
        v = checkpoint(path,lambda:embed(sets))
        checks.append(sha(path))
        centered = v-v.mean(0,dtype="d").astype("f")
        covariance += centered.astype("d").T@centered.astype("d")
        sums[order] += np.repeat(centered,sizes,axis=0)
        if not np.isfinite(covariance).all():
            raise ValueError("invalid covariance")
        print(j+1,TARGET,count,time.monotonic()-start,*guard(),flush=True)
    with open("syn_out.npz","xb") as f:
        np.savez(f,sums=sums,cov=covariance,isolated=isolated)
    receipt = dict(job=job,output=sha("syn_out.npz"),seconds=time.monotonic()-start,
                   smoke=smoke,smoke_cosine=cosine,torch=torch.__version__,passes=TARGET,
                   groups=count,sizes=np.bincount(sizes).tolist(),isolated=sha(root/"isolated.npy"),checks=checks)
    Path("syn_receipt.json").write_text(json.dumps(receipt))
    print(receipt["output"],flush=True)


if __name__=="__main__":
    {"prepare":prepare,"worker":worker}[sys.argv[1]]()
