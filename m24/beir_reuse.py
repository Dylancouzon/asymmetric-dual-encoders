"""B1. Verify both M15 document-only caches without copying the matrices."""
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
import beir_docs as b

ROOT = Path("work/m15/hub_vectors")
HUB = Path.home()/".cache/huggingface/hub"
ORDER = Path("m24/beir_order.json")
DEST = Path("m24/beir_reuse.json")
PIN = "67dd4ff4e36b408110e205643cd956e4d724535eabe47352393580ac0f926854"


def provenance():
    manifest = ROOT/"manifest.json"
    if b.io.sha(manifest)!=PIN:
        raise ValueError("hub metadata")
    m = b.io.read(manifest)
    if (m["model"],m["revision"],m["dim"],m["dtype"],m["max_length"],m["prompt"])!=(
            b.REPO,b.io.REV,b.DIM,"float16",b.MAX_LENGTH,None):
        raise ValueError("wrong encoder")
    return m["datasets"],dict(hub=PIN,teacher=b.TEACHER_HASH,corpus=b.SOURCE_HASH,order=b.io.sha(ORDER),
                               script=b.io.sha(__file__),worker=b.io.sha(b.__file__),helper=b.io.sha(b.io.__file__))


def compare(task,files,row,embed):
    d = ROOT/task
    for name in ("doc_ids.json","doc_vecs.npy"):
        if b.io.sha(d/name)!=files[name]:
            raise ValueError("cache checksum")
    order = b.io.read(ORDER)[task]
    ids = b.io.read(d/"doc_ids.json")
    x = np.load(d/"doc_vecs.npy",mmap_mode="r",allow_pickle=False)
    n = row["count"]
    if (n!=files["n_docs"] or n!=len(ids) or len(set(ids))!=n or x.shape!=(n,b.DIM)
        or x.dtype!=np.float16 or order[0]!=files["doc_ids.json"]):
        raise ValueError("matrix alignment")
    for start in range(0,n,4096):
        block = x[start:start+4096]
        b.validate(block,len(block),np.float16,1e-3)
    path = HUB/("datasets--BeIR--"+task)/"snapshots"/row["revision"]
    paths = []
    for key,item in sorted(row["files"].items()):
        p = path/key
        if p.stat().st_size!=item["size"] or b.io.sha(p)!=item["sha"]:
            raise ValueError("corpus pin")
        paths.append(p)
    picks = np.linspace(0,n-1,256,dtype=np.int64)
    wanted = set(picks)
    texts = []
    h = hashlib.sha256(b"[")
    for i,(expected,(key,text)) in enumerate(zip(ids,b.corpus_rows(paths,1024),strict=True)):
        if expected!=key:
            raise ValueError("id mismatch")
        if i:
            h.update(b", ")
        h.update(json.dumps(text).encode())
        if i in wanted:
            texts.append(text)
    h.update(b"]")
    if h.hexdigest()!=order[1] or len(texts)!=256:
        raise ValueError("historical text alignment")
    print(task,n,"verified IDs, texts and stored vectors",flush=True)
    fresh = embed(texts)
    b.validate(fresh,256,np.float32,1e-5)
    old = x[picks].astype(np.float32)
    cosine = b.agreement(fresh,old)
    print(task,cosine,flush=True)
    return dict(cache=files,ordered=order,sample=b.digest(texts),rows=len(texts),minimum=cosine,
                stored=hashlib.sha256(old).hexdigest(),fresh=hashlib.sha256(fresh).hexdigest())


def main():
    datasets,meta = provenance()
    rows = b.pinned_corpora()
    if sys.argv[1:]==["verify"]:
        r = b.io.read(DEST)
        if r["pins"]!=meta or list(r["data"])!=["fiqa","nq"]:
            raise ValueError("receipt")
        for name,rec in r["data"].items():
            if (rec["cache"]!=datasets[name] or rec["ordered"]!=b.io.read(ORDER)[name]
                or rec["rows"]!=256 or not .999<rec["minimum"]<=1.00001):
                raise ValueError("comparison")
        print("Verified receipt and manifest identities")
        return
    if DEST.exists() or sys.argv[1:]:
        raise ValueError("fresh destination required")
    embed,torch,transformers = b.load_teacher()
    import pyarrow
    result = dict(pins=meta,device="M5 Pro MPS",macos=platform.mac_ver()[0],numpy=np.__version__,
                  pyarrow=pyarrow.__version__,torch=torch.__version__,transformers=transformers,
                  batch_tokens=b.BATCH_TOKENS,data={})
    for name in ("fiqa","nq"):
        result["data"][name] = compare(name,datasets[name],rows[name],embed)
        torch.mps.empty_cache()
    with DEST.open("x") as out:
        json.dump(result,out,indent=2)
        out.write("\n")


if __name__=="__main__":
    main()
