"""Explain a baseline-only SQuAD ranking checksum difference. No new comparison."""
import numpy as np
from repeat import HERE,TOK,ROOT,read,sha,digest,model,session,norm,prepare,save
from pathlib import Path
import os


def main():
    prepare.ROOT=Path(os.environ["M24_INPUT"])
    docs,meta=prepare.get_vectors("squad")
    cohort=read("m25/repeat_cohort.json")["squad"]
    assert meta==cohort["initial"]["inputs"] and sha(HERE/"squad.json")==cohort["private"]
    saved=read("m25/repeat_report.json")["tasks"]["squad"]
    p=read(HERE/"squad.json")
    rows=[x.ids for x in TOK.encode_batch(p["texts"])]
    stock=np.stack(list(model().query_embed(p["texts"],batch_size=32)))
    s=session()
    single=[]
    double=[]
    for i in range(0,len(rows),32):
        batch=rows[i:i+32]
        mask=np.arange(max(map(len,batch)))[None,:]<np.array(list(map(len,batch)))[:,None]
        ids=np.zeros(mask.shape,np.int64)
        ids[mask]=np.concatenate(batch)
        h=s.run(None,{"input_ids":ids,"attention_mask":mask.astype(np.int64)})[0]
        single.append(norm((h*mask[:,:,None]).sum(1)))
        double.append(norm(np.stack([x[m].astype(float).mean(0) for x,m in zip(h,mask,strict=True)])).astype(np.float32))
    a,b=np.vstack(single),np.vstack(double)
    assert np.array_equal(stock,b)
    def rank(x,reference):
        scores=x.astype(float)@docs.astype(float).T
        top=np.argsort(-scores,kind="stable")[:,:10]
        assert digest(top.tolist())==reference["ranking"]
        return scores,top
    x,u=rank(a,saved["control"])
    y,v=rank(b,saved["base"])
    changed=np.flatnonzero((u!=v).any(1))
    assert len(changed)
    swap_gaps=[]
    for i in changed:
        assert [j in p["gold"][i] for j in u[i]]==[j in p["gold"][i] for j in v[i]]
        swap_gaps.extend(abs(y[i,u[i]]-y[i,v[i]]).tolist())
    r=dict(source=sha(__file__),report=sha("m25/repeat_report.json"),changed_queries=len(changed),
           changed_positions=int((u!=v).sum()),changed_sets=int(sum(set(u[i])!=set(v[i]) for i in changed)),
           largest_gap=max(swap_gaps),largest_coordinate=float(abs(a-b).max()),utility_changes=0,
           float64_mean_identical_to_stock=True)
    print(r)
    save(HERE/"rounding.json",r)


if __name__=="__main__":
    main()
