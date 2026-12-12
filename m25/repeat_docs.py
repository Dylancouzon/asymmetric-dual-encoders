"""Offline Stella encoding of the second development shopping title set."""
import json
import os
import hashlib
from pathlib import Path
import shutil
import sys
import time
import psutil
import torch
import numpy as np
import prepare
import teacher
import transformers

HERE=Path("work/m25/r2/repeat")
sha=prepare.sha


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path,obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write("\n")


def manifest():
    job=read("m24/u56.json")["training"]["job"]
    assert teacher.TEACHER_REV==job["rev"]==prepare.REV and not teacher.DOC_PREFIX
    assert teacher.SPEC.pooling=="mean" and teacher.SPEC.post_dense=="2_Dense_1024"
    assert teacher.DEVICE=="mps" and os.environ["HF_HUB_OFFLINE"]=="1"
    assert torch.__version__=="2.8.0" and transformers.__version__=="4.57.6"
    for k,h in job["teacher"].items():
        assert sha(f"m7src/{k}.py")==h
    root=prepare.HUB/"models--NovaSearch--stella_en_400M_v5/snapshots"/prepare.REV
    files={}
    for key in ("model.safetensors","config.json","configuration.py","modeling.py","tokenizer.json",
                "tokenizer_config.json","vocab.txt","special_tokens_map.json",
                "2_Dense_1024/model.safetensors","2_Dense_1024/config.json"):
        p=root/key
        h=sha(p)
        blob=p.resolve().name
        assert h==blob or hashlib.sha1(f"blob {p.stat().st_size}\0".encode()+p.read_bytes()).hexdigest()==blob
        files[key]=h
    assert files["tokenizer.json"]==job["tokenizer"]
    cohort=read("m25/repeat_cohort.json")["esci"]
    assert cohort["source"]==sha("m25/disjoint.py") and sha(HERE/"esci.json")==cohort["private"]
    docs=read(HERE/"esci.json")["docs"]
    assert len(docs)==cohort["documents"]
    return docs,dict(source=sha(__file__),rev=prepare.REV,files=files,teacher=job["teacher"],inputs=cohort["private"],
                     order=teacher.sha_texts(docs),torch=torch.__version__,transformers=transformers.__version__,
                     numpy=np.__version__,precision="fp16 MPS, fp32 output",batch_tokens=4096)


def guard(start):
    state=[time.monotonic()-start,os.getloadavg()[0],psutil.virtual_memory().available,
           torch.mps.driver_allocated_memory(),shutil.disk_usage(HERE).free]
    t,load,mem,driver,disk=state
    if t>=600 or load>=20 or mem<2*2**30 or driver>=9*2**30 or disk<8*2**30:
        raise RuntimeError(state)
    return state


def main(smoke):
    start=time.monotonic()
    guard(start)
    docs,rec=manifest()
    job=HERE/"job.json"
    if not job.exists():
        save(job,rec)
    assert read(job)==rec
    def encode(values):
        x=teacher.encode(values,dtype=torch.float16,batch_tokens=4096)
        assert x.shape==(len(values),1024) and x.dtype==np.float32 and np.isfinite(x).all()
        np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=1e-5)
        return x
    def chunk(i):
        p=HERE/f"title-{i}.npy"
        meta=p.with_suffix(".json")
        subset=docs[i:i+512]
        if not p.exists():
            x=encode(subset)
            with p.open("xb") as f:
                np.save(f,x)
            save(meta,[sha(job),i,teacher.sha_texts(subset),sha(p)])
        assert read(meta)==[sha(job),i,teacher.sha_texts(subset),sha(p)]
        a=np.load(p)
        assert a.shape==(len(subset),1024) and a.dtype==np.float32
        np.testing.assert_allclose(np.linalg.norm(a,axis=1),1.,atol=1e-5)
        return a,sha(p)
    if smoke:
        x=encode(docs[:32])
        print(32,guard(start))
        y,h=chunk(0)
        print(512,guard(start))
        agreement=float((x*y[:32]).sum(1).min())
        assert agreement>.999 and np.array_equal(y,chunk(0)[0])
        save(HERE/"smoke.json",dict(job=sha(job),first=h,agreement=agreement))
        return
    smoke_record=read(HERE/"smoke.json")
    assert smoke_record["job"]==sha(job) and smoke_record["first"]==sha(HERE/"title-0.npy")
    parts={}
    for i in range(0,len(docs),512):
        _,parts[i]=chunk(i)
        print(i,guard(start))
    save(HERE/"done.json",dict(job=rec,smoke=smoke_record,parts=parts,resource=guard(start)))


if __name__=="__main__":
    assert sys.argv[1] in ("smoke","full")
    main(sys.argv[1]=="smoke")
