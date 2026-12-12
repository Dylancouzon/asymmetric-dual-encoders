"""Time the frozen Stella document path without writing vectors."""
import fcntl
import json
from pathlib import Path
import time
import numpy as np
import beir_docs as b

root = Path("work/m24/b1")
task = "cqadup-wordpress"


def run():
    start = time.monotonic()
    path = root/task
    files = b.source_files(path,b.pinned_corpora()[task])
    ids,texts = next(b.blocks(b.corpus_rows(files,1024),1024))
    shard = path/"parts/shard_00000000.npy"
    info = b.io.read(shard.with_suffix(".json"))
    if info["sha256"]!=b.io.sha(shard) or info["texts"]!=b.digest(texts) or info["ids"]!=b.digest(ids):
        raise ValueError("checkpoint")
    prior = np.load(shard)
    b.limits(root,start)
    _,torch,_ = b.load_teacher()
    import teacher
    def encode(n,tokens):
        if time.monotonic()-start>160:
            raise TimeoutError("rate check")
        b.limits(root,start,torch)
        tick = time.monotonic()
        x = teacher.encode(texts[:n],device="mps",dtype=torch.float32,prefix="",max_length=b.MAX_LENGTH,
                           batch_tokens=tokens,model_id=b.REPO,revision=b.io.REV)
        sec = time.monotonic()-tick
        b.validate(x,n,np.float32,1e-5)
        diff = x.astype(np.float16)!=prior[:n]
        report = dict(n=n,tokens=tokens,elapsed=sec,rate=n/sec,different_rows=int(diff.any(1).sum()),
                      cosine=b.agreement(x,prior),limits=b.limits(root,start,torch))
        torch.mps.empty_cache()
        print(json.dumps(report),flush=True)
    print(json.dumps(dict(script=b.io.sha(__file__),parent=b.io.sha(b.__file__),shard=info["sha256"],task=task)),flush=True)
    for budget in (4096,8192,16384):
        encode(96,budget)
    for n in (256,512):
        for budget in (8192,4096,16384,16384,4096,8192):
            encode(n,budget)


if __name__=="__main__":
    with (root/"worker.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
