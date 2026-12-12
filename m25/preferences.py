"""Align verified U4/U5 labels and documents with exact U56 training tokens."""
import hashlib
import os
from pathlib import Path
import sys
import time
import numpy as np
from nano import read,save,sha,digest,fit_inputs,STELLA,model
from learn import TOK,OUT,guard
from extra import overlap


def matched(tag,lookup):
    sq=tag=="u5"
    root=Path(os.environ["M24_INPUT"])/("paragraphs" if sq else "judged")
    rec=read(f"m24/{tag}_source.json")["manifest"]["inputs"]["data"]
    assert read(root/"meta.json")==rec and sha(root/"meta.json")==read("m24/overlap.json")["sets"][tag]["input"]
    assert rec["teacher"]==STELLA and rec["teacher_code"]==sha("m7src/teacher.py")
    name="docs" if sq else "titles"
    assert sha(root/(name+".npy"))==rec[name]["sha"]
    d=np.load(root/(name+".npy"))
    assert d.shape==(rec["n_docs" if sq else "n_documents"],1024) and d.dtype==np.float32
    np.testing.assert_allclose(np.linalg.norm(d,axis=1),1,atol=1e-5)
    if sq:
        assert sha(root/"pairs.json")==rec["pairs"]
        q,pos=read(root/"pairs.json")
        labels=[({p},set()) for p in pos]
    else:
        assert sha(root/"questions.json")==rec["questions"] and sha(root/"pairs.npy")==rec["pairs"]
        q=read(root/"questions.json")
        labels=[(set(),set()) for _ in q]
        pairs=np.load(root/"pairs.npy")
        assert pairs.shape==(rec["n_pairs"],3) and pairs.min()>=0
        for i,p,n in pairs:
            labels[i][0].add(int(p))
            labels[i][1].add(int(n))
    assert len(q)==len(labels)==rec["n_queries"] and hashlib.sha256(b"".join(s.encode()+b"\0" for s in q)).hexdigest()==rec["queries"]["order"]
    assert all(p and (sq or n) and not p&n and min(p|n)>=0 and max(p|n)<len(d) for p,n in labels)
    keep=overlap(TOK,q)
    rows=[(int(i),lookup[t]) for i in keep if (t:=tuple(TOK.encode(q[i]).ids)) in lookup]
    assert len(rows)>=4096 and len({r[1] for r in rows})==len(rows)
    print(tag,"matched",len(rows),flush=True)
    return q,d,labels,rows,dict(manifest=sha(root/"meta.json"),eligible=len(rows),matched=digest(rows))


def prepare(seed,smoke=False):
    t=time.monotonic()
    ids,ptr,mats=fit_inputs()
    enc=model()
    rng=np.random.default_rng(seed)
    meta=dict(seed=seed,source=sha(__file__),inputs=sha("m24/u56.json"),exclusion=sha("m25/extra.py"))
    joint=[]
    for src,tag in enumerate(("u5","u4")):
        lookup={tuple(ids[ptr[i]:ptr[i+1]]):i for i in range(src*65536,(src+1)*65536)}
        assert len(lookup)==65536
        q,d,labels,eligible,m=matched(tag,lookup)
        choose=rng.choice(len(eligible),4096,replace=False)
        if smoke:
            choose=choose[:128]
        chosen=[eligible[i] for i in choose]
        yi=np.array([i for _,i in chosen])
        target=np.stack([mats[i//4096][i%4096] for i in yi])
        x=np.stack(list(enc.query_embed([q[i] for i,_ in chosen],batch_size=32)))
        refs=[]
        for start in range(0,len(yi),64):
            scores=target[start:start+64]@d.T
            raw=x[start:start+64]@d.T if src==0 else None
            for j,(i,_) in enumerate(chosen[start:start+64]):
                pos,neg=map(sorted,labels[i])
                scores[j,pos]=-np.inf
                other=np.argpartition(-scores[j],14)[:15]
                if src==0:
                    raw[j,pos]=-np.inf
                    hard=int(raw[j].argmax())
                else:
                    hard=neg[(d[neg]@x[start+j]).argmax()]
                assert not (set(other)|{hard})&set(pos)
                refs.append([pos[0],*sorted(map(int,other)),hard])
            if start in (0,64,4032):
                print(tag,start+64,guard(t),flush=True)
        bank=d[np.asarray(refs)]
        gap=((bank[:,0]-bank[:,-1])*target).sum(1)
        m.update(ordered=digest(chosen),selection=digest(refs),disagree=int((gap<=0).sum()),size=len(yi))
        meta[tag]=m
        joint.append((yi,target,bank))
    order=rng.permutation(sum(len(x[0]) for x in joint))
    path=OUT/f"bank-{seed}.npz"
    if not smoke:
        with path.open("xb") as f:
            np.savez(f,**{k:np.concatenate(a)[order] for k,a in zip(["ix","teacher","docs"],zip(*joint))})
        meta.update(bank=sha(path),order=digest(order.tolist()),resource=guard(t))
        save(path.with_suffix(".json"),meta)
    print(meta,flush=True)


if __name__=="__main__":
    prepare(int(sys.argv[1]),"smoke" in sys.argv)
