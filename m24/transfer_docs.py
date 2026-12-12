"""T1. Encode one ordered document list with the same offline Stella on either Mac."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np

ROOT = Path("work/m24/transfer")
PINS = Path("m24/transfer_pins.json")
REV = "ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20"
STEP = 512


def sha(p):
    with open(p,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,data):
    temp = path.with_suffix(path.suffix+".partial")
    with temp.open("wb") as f:
        if isinstance(data,np.ndarray):
            np.save(f,data,allow_pickle=False)
        else:
            f.write(json.dumps(data,indent=2,allow_nan=False).encode())
    temp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def validate(x,n):
    if x.dtype!=np.float32 or x.shape!=(n,1024) or not np.allclose(np.linalg.norm(x,axis=1),1.,atol=1.e-5,rtol=0.):
        raise ValueError("invalid vectors")


def specification(name,job,where):
    if where not in ("studio","local") or (where=="studio" and name not in ("govt","fixture")):
        raise ValueError("worker assignment")
    return dict(name=name,machine=where,job=job,revision=REV,source=sha(__file__),pins=sha(PINS),step=STEP,
                max_length=512,batch_tokens=4096,prefix="",precision="fp16 MPS, fp32 output")


def get(name,docs):
    data = ROOT/(name+".npy")
    meta = read(data.with_suffix(".json"))
    job = hashlib.sha256(json.dumps(docs,indent=2).encode()).hexdigest()
    if meta["spec"]!=specification(name,job,meta["machine"]) or meta["sha"]!=sha(data):
        raise ValueError("index provenance")
    d = np.load(data)
    validate(d,len(docs))
    return d,meta


def checkpoint(path,spec,fn,n):
    stamp = path.with_suffix(".json")
    if not stamp.exists():
        x = fn()
        validate(x,n)
        write(path,x)
        write(stamp,[spec,sha(path)])
    if read(stamp)!=[spec,sha(path)]:
        raise ValueError("shard receipt")
    x = np.load(path)
    validate(x,n)
    return x


def worker(name,expected,where,smoke):
    start = time.monotonic()
    remote = where=="studio"
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",M7_DEVICE="mps",M7_ENCODER="stella-400M-v5")
    sys.path.insert(0,"m7src")
    if name not in ("cloud","govt","guten","fixture") or where not in ("studio","local"):
        raise ValueError("job name")
    if remote and name not in ("govt","fixture"):
        raise ValueError("remote job")
    pins = read(PINS)
    home = Path(os.getenv("HF_HOME",Path.home()/".cache/huggingface"))
    for k in ("HF_HUB_CACHE","HUGGINGFACE_HUB_CACHE","TRANSFORMERS_CACHE","PYTORCH_TRANSFORMERS_CACHE",
              "PYTORCH_PRETRAINED_BERT_CACHE","HF_MODULES_CACHE"):
        if k in os.environ:
            raise ValueError(("cache override",k))
    root = home/"hub/models--NovaSearch--stella_en_400M_v5/snapshots"/REV
    if sha(PINS)!="bdf8f413a0c9f1477ba6a41500f90ef21665bea7c82249fae3e968ac80275dc6":
        raise ValueError("Stella pins")
    for k,path in (("encoder",root),("code",Path("m7src"))):
        for f,h in pins[k].items():
            if sha(path/f)!=h:
                raise ValueError(("dependency",f))
    if name=="fixture":
        docs = [" ".join(["example"]*n) for n in (5,30,100,237,508,514,600,200)]*65
        expected = hashlib.sha256(json.dumps(docs,indent=2).encode()).hexdigest()
    else:
        src = ROOT/(name+".docs.json")
        if sha(src)!=expected:
            raise ValueError("document order")
        docs = read(src)
    import teacher as t
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers.utils.hub import cached_file
    for f in pins["encoder"]:
        fn = hf_hub_download if f.startswith("2_Dense_1024/") else cached_file
        path = Path(fn(t.TEACHER,f,revision=REV,local_files_only=True))
        if not path.samefile(root/f):
            raise ValueError(("resolved path",f))
    if (t.TEACHER_REV!=REV or t.DOC_PREFIX or t.DEVICE!="mps" or t.SPEC.post_dense!="2_Dense_1024"
        or t.SPEC.pooling!="mean" or torch.__version__!="2.8.0" or transformers.__version__!="4.57.6"):
        raise ValueError("encoder")
    torch.set_num_threads(15 if remote else 6)
    def guard():
        load = os.getloadavg()[0]
        used = torch.mps.driver_allocated_memory()/2**30
        free = shutil.disk_usage(".").free/2**30
        if (remote and load>26) or used>(40 if remote else 12) or free<(50 if remote else 15):
            raise RuntimeError(("resources",load,used,free))
        if time.monotonic()-start>3*3600:
            raise RuntimeError("three hour worker cap")
        return dict(driver_GiB=round(used,3),load=round(load,2),disk_GiB=round(free,2))
    def encode(texts):
        guard()
        x = t.encode(texts,prefix="",max_length=512,dtype=torch.float16,batch_tokens=4096)
        validate(x,len(texts))
        return x
    spec = specification(name,expected,where)
    root = ROOT/(name+".parts")
    root.mkdir(exist_ok=True,parents=True)
    guard()
    small = encode(docs[:32])
    print(name,"smoke",len(small),time.monotonic()-start,guard(),flush=True)
    parts = []
    for i in range(0,len(docs),STEP):
        path = root/f"{i}.npy"
        sub = docs[i:i+STEP]
        x = checkpoint(path,[spec,i],lambda:encode(sub),len(sub))
        if not i:
            agreement = float((small*x[:len(small)]).sum(1).min())
            if not agreement>.999:
                raise ValueError("batch agreement")
            np.testing.assert_array_equal(x,checkpoint(path,[spec,i],None,len(sub)))
        parts.append(x)
        usage = guard()
        if i<2*STEP or (i+STEP)%(STEP*4)==0 or i+STEP>=len(docs):
            print(name,"progress",i+len(x),len(docs),time.monotonic()-start,usage,flush=True)
        if smoke and len(parts)==2:
            return
    if smoke:
        raise ValueError("missing second block")
    vec = np.vstack(parts)
    validate(vec,len(docs))
    dest = ROOT/(name+".npy")
    if dest.with_suffix(".json").exists():
        existing,previous = get(name,docs)
        if previous["spec"]!=spec:
            raise ValueError("worker changed")
        np.testing.assert_array_equal(existing,vec)
    else:
        write(dest,vec)
        write(dest.with_suffix(".json"),dict(spec=spec,sha=sha(dest),machine=where,agreement=agreement,
              torch=torch.__version__,transformers=transformers.__version__,seconds=time.monotonic()-start))
    get(name,docs)
    print(name,"complete",sha(dest),sha(dest.with_suffix(".json")),guard(),flush=True)


if __name__=="__main__":
    _,name,expected,where,mode = sys.argv
    if mode not in ("smoke","run"):
        raise ValueError("mode")
    worker(name,expected,where,mode=="smoke")
