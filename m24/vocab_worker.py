"""Offline Stella word and pair probes. The worker receives token IDs, never evaluation inputs."""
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


def main():
    os.environ.update(HF_HUB_OFFLINE="1",M7_DEVICE="mps",M7_ENCODER="stella-400M-v5")
    sys.path.insert(0,"m7src")
    import torch
    import teacher as t
    with open("numeric.json") as f:
        rec = json.load(f)
    if (rec["teacher"]!=sha(t.__file__) or rec["script"]!=sha(__file__) or
        t.TEACHER_REV!=rec["rev"] or t.DEVICE!="mps" or not torch.backends.mps.is_available()):
        raise ValueError("environment")
    torch.set_num_threads(15)
    tok,model = t.load_teacher(dtype=torch.float16)
    dense = t.load_post_dense(t.SPEC)
    pre = tok(t.QUERY_PREFIX,add_special_tokens=False)["input_ids"]
    @torch.no_grad()
    def batch(part):
        n = max(map(len,part))
        data = [[tok.cls_token_id,*pre,*row,tok.sep_token_id]+[tok.pad_token_id]*(n-len(row)) for row in part]
        ids = torch.tensor(data,device="mps")
        mask = (ids!=tok.pad_token_id).long()
        h = model(input_ids=ids,attention_mask=mask).last_hidden_state
        return t.pool_project_normalize(h,mask,"mean",dense).cpu().numpy()
    for name,digest in rec["inputs"].items():
        if sha(name+".ids")!=digest:
            raise ValueError("input")
        ids = json.loads(Path(name+".ids").read_text())
        if any(not row or min(row)<999 or max(row)>=30522 for row in ids):
            raise ValueError("token ID")
        check = batch(ids[:32])
        start = time.monotonic()
        files = []
        for j in range(0,len(ids),8192):
            p = Path(f"{name}-{j}.npy")
            stamp = p.with_suffix(".json")
            if stamp.exists():
                if json.loads(stamp.read_text())!=[sha("numeric.json"),sha(p)]:
                    raise ValueError("resume mismatch")
                print("resumed",name,j,flush=True)
            else:
                if os.getloadavg()[0]>26:
                    raise RuntimeError("shared machine busy")
                blocks = []
                for i in range(j,min(j+8192,len(ids)),512):
                    v = batch(ids[i:i+512])
                    if not np.allclose(np.linalg.norm(v,axis=1),1,atol=1.e-5):
                        raise ValueError("unit vectors")
                    if i==0:
                        cosine = float(np.min((check*v[:32]).sum(1)))
                        if cosine<.999:
                            raise ValueError("batch")
                        print("smoke",name,cosine,time.monotonic()-start,flush=True)
                    blocks.append(v)
                with p.open("xb") as f:
                    np.save(f,np.vstack(blocks))
                stamp.write_text(json.dumps([sha("numeric.json"),sha(p)]))
                print(name,j+len(np.vstack(blocks)),time.monotonic()-start,torch.mps.driver_allocated_memory(),flush=True)
            files.append(p)
        with open(name+".npy","xb") as f:
            np.save(f,np.vstack([np.load(p) for p in files]))
        with open(name+".receipt","x") as f:
            json.dump(dict(input=sha("numeric.json"),n=len(ids),output=sha(name+".npy"),
                           seconds=time.monotonic()-start,torch=torch.__version__,prefix=t.QUERY_PREFIX),f)


if __name__=="__main__":
    main()
