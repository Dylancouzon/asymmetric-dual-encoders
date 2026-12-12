"""U35. Average lexical and query hidden states before the same affine projection."""
import json
import os
from pathlib import Path
import time
import numpy as np
from dict_worker import sha,teacher


def main():
    job = json.loads(Path("states_job.json").read_text())
    if (job["worker"]!=sha(__file__) or job["teacher"]!=sha("m7src/teacher.py")
        or job["helper"]!=sha("dict_worker.py") or job["input"]!=sha("states_input.npz")
        or job["vocab"]!=sha("states_vocab.npz") or os.getloadavg()[0]>25):
        raise ValueError("inputs")
    with np.load("states_input.npz") as f:
        tokens,links,offsets,counts = f["tokens"],f["links"],f["offsets"],f["counts"]
    with np.load("states_vocab.npz") as f:
        idx,ptr,ids = f["idx"],f["ptr"],f["ids"]
    if (len(tokens)!=len(links) or len(offsets)!=job["n"]+1 or offsets[0] or offsets[-1]!=len(tokens)
        or np.diff(offsets).min()<1 or len(counts)!=len(idx) or len(ptr)!=len(idx)+1
        or ptr[-1]!=len(ids) or links.max()>=len(idx) or tokens.min()<0 or tokens.max()>=30522):
        raise ValueError("shape")
    active = np.flatnonzero(counts>=8)
    if len(active)!=job["active"]:
        raise ValueError("active")
    encode,t,torch = teacher()
    if t.DEVICE!="mps" or t.TEACHER_REV!=job["rev"] or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    tok,model = t.load_teacher(dtype=torch.float16)
    dense = t.load_post_dense(t.SPEC)
    head = [tok.cls_token_id]+tok(t.QUERY_PREFIX,add_special_tokens=False)["input_ids"]
    if job["longest"]+len(head)+1>512:
        raise ValueError("length")
    start = time.monotonic()
    def progress(k,n):
        mem = torch.mps.driver_allocated_memory()
        load = os.getloadavg()[0]
        elapsed = time.monotonic()-start
        print(k,n,elapsed,mem,load,flush=True)
        if mem>40*2**30 or elapsed>1500 or load>26:
            raise RuntimeError("resource")
    w,bias = dense
    w = w.cpu().numpy()
    b = 0 if bias is None else bias.cpu().numpy()
    def project(x):
        return x@w.T+b
    r = dict(job=sha("states_job.json"),prefix=t.QUERY_PREFIX,torch=torch.__version__,agreement=[])
    @torch.no_grad()
    def batch(rows,check=False):
        width = max(map(len,rows))
        seq = [head+row+[tok.sep_token_id]+[tok.pad_token_id]*(width-len(row)) for row in rows]
        x = torch.tensor(seq,device="mps")
        mask = torch.tensor([[1]*(len(head)+len(row)+1)+[0]*(width-len(row)) for row in rows],device="mps")
        h = model(input_ids=x,attention_mask=mask).last_hidden_state
        hidden = h.float().cpu().numpy()
        lengths = np.array([len(head)+len(row)+1 for row in rows],"i4")
        use = np.arange(hidden.shape[1])[None,:]<lengths[:,None]
        avg = (hidden*use[:,:,None]).sum(1)/lengths[:,None].astype("f")
        if check:
            q = t.pool_project_normalize(h,mask,"mean",dense).cpu().numpy()
            v = project(avg)
            v /= np.linalg.norm(v,axis=1,keepdims=True)
            c = float((v*q).sum(1).min())
            if c<.999:
                raise ValueError("projection")
            r["agreement"].append(c)
            p = project(hidden[0,:lengths[0]]).mean(0)
            np.testing.assert_allclose(p,project(avg[:1])[0],atol=2.e-5)
            return q
        return hidden[:,len(head):],avg
    def row(i):
        return tokens[offsets[i]:offsets[i+1]].tolist()
    for n in (16,128):
        probe = batch([row(i) for i in range(n)],True)
        progress("smoke",n)
    target = np.zeros((len(idx),w.shape[1]),"d")
    context = np.zeros_like(target)
    check = np.zeros(len(idx),"i8")
    order = np.argsort(np.diff(offsets),kind="stable")
    i,checkpoint = 0,0
    cache = Path("states_checkpoint.npz")
    if cache.exists():
        with np.load(cache) as f:
            if str(f["job"])!=r["job"]:
                raise ValueError("job")
            i = int(f["i"])
            target[:],context[:],check[:] = f["target"],f["context"],f["check"]
            checkpoint = i//65536
            progress("resume",i)
    while i<len(order):
        j = i+1
        while j<len(order) and j-i<512 and (j+1-i)*(len(head)+1+offsets[order[j]+1]-offsets[order[j]])<=16384:
            j+=1
        part = order[i:j]
        hidden,avg = batch([row(k) for k in part])
        for h,k in enumerate(part):
            start_k,end_k = offsets[k:k+2]
            for pos in np.flatnonzero(links[start_k:end_k]>=0):
                key = links[start_k+pos]
                if counts[key]<8:
                    continue
                lo,hi = ptr[key:key+2]
                seg = start_k+pos
                if seg+hi-lo>end_k or not np.array_equal(tokens[seg:seg+hi-lo],ids[lo:hi]):
                    raise ValueError("alignment")
                target[key] += hidden[h,pos:pos+hi-lo].mean(0)
                context[key] += avg[h]
                check[key] += 1
        if i<1024 or j//16384!=i//16384:
            progress("rows",j)
        i = j
        if i//65536>checkpoint:
            with cache.with_suffix(".tmp").open("wb") as f:
                np.savez(f,job=r["job"],i=i,target=target,context=context,check=check)
            cache.with_suffix(".tmp").replace(cache)
            checkpoint = i//65536
    np.testing.assert_array_equal(check[active],counts[active])
    single = np.empty((len(active),w.shape[1]),"f")
    for i in range(0,len(active),512):
        rows = [ids[ptr[k]:ptr[k+1]].tolist() for k in active[i:i+512]]
        hidden,_ = batch(rows)
        for j,a in enumerate(rows):
            single[i+j] = hidden[j,:len(a)].mean(0)
        if i%8192==0:
            progress("single",i+len(rows))
    def means(x):
        return project((x[active]/counts[active,None]).astype("f"))
    path = Path("states_out.npz")
    with path.open("xb") as f:
        np.savez(f,idx=idx[active],natural=means(target),context=means(context),single=project(single),probe=probe)
    r.update(out=sha(path),seconds=time.monotonic()-start)
    with open("states_receipt.json","x") as f:
        json.dump(r,f,indent=2)
    progress("done",len(active))


if __name__=="__main__":
    main()
