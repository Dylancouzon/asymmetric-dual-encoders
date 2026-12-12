"""U21. Sum teacher deletion effects per token. Return only numeric aggregates."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np


def sha(p):
    with open(p,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def run():
    sys.path.insert(0,"m7src")
    os.environ.update(M7_DEVICE="mps",M7_ENCODER="stella-400M-v5",HF_HUB_OFFLINE="1")
    import teacher as t
    import torch
    rec = json.loads(Path("local.json").read_text())
    if (sha(__file__)!=rec["worker"] or sha("omit.json")!=rec["inputs"] or sha(t.__file__)!=rec["teacher"]
        or t.TEACHER_REV!="ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20" or t.DEVICE!="mps"):
        raise ValueError("inputs")
    groups = json.loads(Path("omit.json").read_text())
    rows,changes = [],[]
    for ids,pos,length in groups:
        i = len(rows)
        rows.append(ids)
        for j in pos:
            changes.append((i,len(rows),ids[j],length))
            rows.append(ids[:j]+ids[j+1:])
    torch.set_num_threads(15)
    tok,model = t.load_teacher(dtype=torch.float16)
    prefix = [tok.cls_token_id,*tok(t.QUERY_PREFIX,add_special_tokens=False)["input_ids"]]
    dense = t.load_post_dense(t.SPEC)
    @torch.no_grad()
    def forward(part):
        width = max(map(len,part))
        batch = [prefix+r+[tok.sep_token_id]+[0]*(width-len(r)) for r in part]
        ids = torch.tensor(batch,device="mps")
        mask = (ids!=0).long()
        h = model(input_ids=ids,attention_mask=mask).last_hidden_state
        return t.pool_project_normalize(h,mask,"mean",dense).cpu().numpy()
    order = np.argsort([len(r) for r in rows],kind="stable")
    start = time.monotonic()
    y = np.empty((len(rows),1024),"f")
    check = forward([rows[i] for i in order[:32]])
    i = 0
    sizes = []
    while i<len(order):
        j = i+1
        while j<len(order) and (j+1-i)*(len(prefix)+len(rows[order[j]])+1)<=16384:
            j+=1
        idx = order[i:j]
        y[idx] = forward([rows[k] for k in idx])
        if i==0:
            minimum = float((y[idx[:32]]*check).sum(1).min())
            if minimum<.999:
                raise ValueError("batch")
        if i==0 or j//8192!=i//8192:
            load = os.getloadavg()[0]
            memory = torch.mps.driver_allocated_memory()
            if load>26 or memory>40*2**30:
                raise RuntimeError("shared resource guard")
            print(j,len(rows),time.monotonic()-start,memory,load,flush=True)
        sizes.append(j-i)
        i = j
    if not np.allclose(np.linalg.norm(y,axis=1),1,atol=1.e-5):
        raise ValueError("vectors")
    sums = np.zeros((30522,1024),"f")
    count = np.zeros(30522,"i4")
    for i,j,key,length in changes:
        sums[key]+=length*(y[i]-y[j])
        count[key]+=1
    keys = np.flatnonzero(count)
    with open("omit_out.npz","xb") as f:
        np.savez(f,keys=keys,sums=sums[keys],count=count[keys],sample=y[:64])
    report = dict(input=sha("local.json"),output=sha("omit_out.npz"),prefix=t.QUERY_PREFIX,rev=t.TEACHER_REV,
                  torch=torch.__version__,seconds=time.monotonic()-start,n=len(rows),tokens=len(keys),
                  min_batch=min(sizes),max_batch=max(sizes),smoke=minimum)
    with open("omit_receipt.json","x") as f:
        json.dump(report,f)
    print(report,flush=True)


if __name__=="__main__":
    run()
