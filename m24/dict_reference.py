"""Independently replay U26 on the laptop with smaller batches and sampled keys."""
from pathlib import Path
import json
import numpy as np
from prepare import ROOT,REV,sha

OUT = ROOT/"edge_dictionary"


def run():
    import torch
    import teacher as t
    job = json.loads((OUT/"edge_job.json").read_text())
    if (job["keys"]!=sha(OUT/"edge_keys.npz") or t.TEACHER_REV!=REV or job["rev"]!=REV
        or job["teacher"]!=sha(t.__file__) or t.DEVICE!="mps"):
        raise ValueError("inputs")
    with np.load(OUT/"edge_keys.npz") as f:
        flat,ptr,pairs = f["ids"],f["ptr"],f["pairs"]
    sel = np.linspace(0,len(pairs)-1,512,dtype=int)
    tokenizer,model = t.load_teacher(dtype=torch.float16)
    dense = t.load_post_dense(t.SPEC)
    prompt = tokenizer(t.QUERY_PREFIX,add_special_tokens=False)["input_ids"]
    seq = []
    for u,v in pairs[sel]:
        a = flat[ptr[u]:ptr[u+1]].tolist()
        b = flat[ptr[v]:ptr[v+1]].tolist()
        for tail in [a,b,a+b]:
            seq.append(tokenizer.build_inputs_with_special_tokens(prompt+tail))
    chunks = []
    with torch.no_grad():
        for i in range(0,len(seq),64):
            inputs = tokenizer.pad({"input_ids":seq[i:i+64]},padding=True,return_tensors="pt")
            x,m = inputs["input_ids"].to("mps"),inputs["attention_mask"].to("mps")
            h = model(input_ids=x,attention_mask=m).last_hidden_state
            chunks.append(t.pool_project_normalize(h,m,"mean",dense).cpu().numpy())
    vectors = np.vstack(chunks).reshape(-1,3,1024)
    a,b,c = vectors.transpose(1,0,2)
    with (OUT/"reference.npz").open("xb") as f:
        np.savez(f,idx=sel,delta=c-(a+b)/2)
    with (OUT/"reference.json").open("x") as f:
        json.dump(dict(script=sha(__file__),job=sha(OUT/"edge_job.json"),output=sha(OUT/"reference.npz"),
                       torch=torch.__version__,prompt=t.QUERY_PREFIX,n=len(sel)),f)
    print("reference",len(sel))


if __name__=="__main__":
    run()
