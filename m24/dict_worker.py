"""U26 offline worker. Only frozen numeric keys are input. Int8 residuals come back."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load_keys(path,job):
    if sha(path)!=job["keys"]:
        raise ValueError("key digest")
    with np.load(path) as f:
        ptr,ids,pairs = f["ptr"],f["ids"],f["pairs"]
    if (len(ptr)!=job["words"]+1 or ptr[0]!=0 or not (np.diff(ptr)>0).all()
        or ptr[-1]!=len(ids) or ids.min()<0 or ids.max()>=30522 or pairs.shape!=(job["n"],2)
        or pairs.min()<0 or pairs.max()>=len(ptr)-1):
        raise ValueError("ranges")
    return [tuple(ids[i:j].tolist()) for i,j in zip(ptr,ptr[1:])],pairs


def teacher():
    sys.path.insert(0,"m7src")
    os.environ.update(HF_HUB_OFFLINE="1",M7_DEVICE="mps",M7_ENCODER="stella-400M-v5")
    import teacher as t
    import torch
    torch.set_num_threads(15)
    tok,model = t.load_teacher(dtype=torch.float16)
    dense = t.load_post_dense(t.SPEC)
    head = [tok.cls_token_id]+tok(t.QUERY_PREFIX,add_special_tokens=False)["input_ids"]
    @torch.no_grad()
    def encode(rows):
        out = np.empty((len(rows),1024),"f")
        order = np.argsort(list(map(len,rows)),kind="stable")
        i = 0
        while i<len(rows):
            j = i+1
            while j<len(rows) and (len(head)+len(rows[order[j]])+1)*(j-i+1)<=16384 and j-i<640:
                j+=1
            part = order[i:j]
            width = len(rows[part[-1]])
            if width+len(head)+1>512:
                raise ValueError("length")
            ids = [head+list(rows[k])+[tok.sep_token_id]+[tok.pad_token_id]*(width-len(rows[k])) for k in part]
            mask = [[1]*(len(head)+len(rows[k])+1)+[0]*(width-len(rows[k])) for k in part]
            x = torch.tensor(ids,device="mps")
            m = torch.tensor(mask,device="mps")
            h = model(input_ids=x,attention_mask=m).last_hidden_state
            out[part] = t.pool_project_normalize(h,m,"mean",dense).cpu().numpy()
            i = j
        np.testing.assert_allclose(np.linalg.norm(out,axis=1),1.,atol=1.e-5)
        return out
    return encode,t,torch


def run():
    job = json.loads(Path("edge_job.json").read_text())
    root = Path("edge_cache")
    root.mkdir(exist_ok=True)
    words,pairs = load_keys("edge_keys.npz",job)
    if job["worker"]!=sha(__file__) or job["teacher"]!=sha("m7src/teacher.py") or os.getloadavg()[0]>26:
        raise ValueError("resources or version")
    encode,t,torch = teacher()
    if t.DEVICE!="mps" or job["rev"]!=t.TEACHER_REV or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    start = time.monotonic()
    info = dict(job=sha("edge_job.json"),torch=torch.__version__,prefix=t.QUERY_PREFIX,parts={})
    def progress(name,n):
        mem = torch.mps.driver_allocated_memory()
        load = os.getloadavg()[0]
        elapsed = time.monotonic()-start
        print(name,n,elapsed,mem,load,flush=True)
        if mem>40*2**30 or load>26 or elapsed>1800:
            raise RuntimeError("resource guard")
    def block(name,make):
        p = root/(name+".npz")
        meta = p.with_suffix(".json")
        if meta.exists():
            if json.loads(meta.read_text())!=[info["job"],sha(p)]:
                raise ValueError("checkpoint")
        else:
            with p.open("xb") as f:
                np.savez(f,**make())
            meta.write_text(json.dumps([info["job"],sha(p)]))
        info["parts"][name] = sha(p)
        with np.load(p) as f:
            return dict(f)
    def probe(ij):
        return encode([words[u]+words[v] for u,v in ij])
    small = probe(pairs[:32])
    progress("smoke",32)
    large = probe(pairs[:640])
    progress("smoke",640)
    info["agreement"] = float((small*large[:32]).sum(1).min())
    if info["agreement"]<.999:
        raise ValueError("batch")
    def singles():
        chunks = []
        for i in range(0,len(words),16384):
            chunks.append(encode(words[i:i+16384]))
            progress("single",i+len(chunks[-1]))
        return dict(values=np.vstack(chunks))
    single = block("single",singles)["values"]
    q = np.empty((len(pairs),1024),"i1")
    s = np.empty(len(pairs),"f")
    for i in range(0,len(pairs),16384):
        part = pairs[i:i+16384]
        def delta():
            v = probe(part)-.5*(single[part[:,0]]+single[part[:,1]])
            scale = np.maximum(np.abs(v).max(1),1.e-9)/127
            codes = np.rint(v/scale[:,None]).clip(-127,127).astype("i1")
            return dict(codes=codes,scale=scale)
        name = "part"+str(i)
        data = block(name,delta)
        q[i:i+len(part)],s[i:i+len(part)] = data["codes"],data["scale"]
        if i==0:
            check = block(name,lambda:None)
            np.testing.assert_array_equal(data["codes"],check["codes"])
            np.testing.assert_array_equal(data["scale"],check["scale"])
            info["resume"] = True
        progress("pair",i+len(part))
    with open("edge_out.npz","xb") as f:
        np.savez(f,codes=q,scale=s)
    info.update(seconds=time.monotonic()-start,out=sha("edge_out.npz"))
    with open("edge_receipt.json","x") as f:
        json.dump(info,f,indent=2)
    print(info["out"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="run":
        run()
    elif sys.argv[1]=="job":
        root = Path("work/m24/edge_dictionary")
        job = json.loads((root/"origin.json").read_text())
        load_keys(root/"edge_keys.npz",job)
        job.update(worker=sha(__file__))
        with (root/"edge_job.json").open("x") as f:
            json.dump(job,f,indent=2)
