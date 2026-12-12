"""Source effects on pooling. Use one fixed global table for all queries."""
import time
import sys
import numpy as np
import torch
from torch.nn import functional as F
from pooling import OUT,PIECE,contextual,tensors,session,TOK
from nano import sha,ROOT,read,save,fit_inputs,digest,norm
from backbone import guard,Nano
from learn import predict
import screen
from development import data,TASKS


def rarity(freq,n):
    w=1+np.log((n+1)/(freq+1))
    w=np.sqrt(w/np.median(w)).astype(np.float32)
    w[[101,102]]=1.
    return w


def fit():
    ids,ptr,_=fit_inputs()
    freq=np.zeros(30522,np.int64)
    bank={}
    states={}
    rec=dict(source=sha(__file__),inputs=sha("m24/u56.json"),banks={},params={},tables={})
    def count(selection):
        out=np.zeros(30522,np.int64)
        for i in selection:
            out[np.unique(ids[ptr[i]:ptr[i+1]])]+=1
        return out
    for seed in (25,26,27):
        f=OUT/f"bank-{seed}.npz"
        r=read("m25/idf.json")["inputs"]["seeds"][str(seed)]
        assert sha(f)==r["bank"] and sha(OUT/f"idf-{seed}.npy")==r["table"]
        ix=np.load(f)["ix"]
        a,b=ix[ix<65536],ix[ix>=65536]
        assert len(set(a))==len(set(b))==4096
        ca,cb=count(a),count(b)
        w=np.load(OUT/f"idf-{seed}.npy")
        assert np.array_equal(rarity(ca+cb,len(ix)),w)
        rec["banks"][seed]=dict(sha=r["bank"],ix=digest(ix.tolist()),table=r["table"])
        states["M1",seed]=np.maximum(rarity(ca,len(a)),rarity(cb,len(b)))
        states["M3",seed]=w
        states["M4",seed]=w
    states["M2",0]=rarity(count(range(131072)),131072)
    info=read("m25/df.json")
    assert info["digest"]==sha(OUT/"df.npy") and info["source"]==sha("m25/docfreq.py")
    states["M5",0]=rarity(np.load(OUT/"df.npy"),info["count"])
    states["M6",25]=states["M3",25]
    for (k,seed),w in sorted(states.items()):
        rec["params"][k]=34540672+30522*(2 if k=="M4" else 1)
        rec["tables"][f"{k}-{seed}"]=digest(w.tolist())
    rec["I5"]=read("m25/multiview.json")["inputs"]["records"]["I5-25"]["checkpoint"]
    rec["documents"]=sha("m25/df.json")
    return rec,states


@torch.no_grad()
def generate(z,states,texts):
    s=session()
    rows=[x.ids for x in TOK.encode_batch(texts)]
    groups=[tensors(rows[i:i+32],contextual(rows[i:i+32],s)) for i in range(0,len(rows),32)]
    ref=torch.cat([F.normalize((h*m[:,:,None]).sum(1)) for _,m,h,_ in groups]).numpy()
    np.testing.assert_allclose(ref,z["x"],atol=1e-5)
    for (k,seed),w in states.items():
        if k=="M6":
            p=OUT/"I5-25.pt"
            assert sha(p)==read("m25/multiview.json")["inputs"]["records"]["I5-25"]["checkpoint"]
            net=Nano().eval()
            net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
        result=[]
        for ids,mask,h,_ in groups:
            ww=torch.tensor(w)[ids]*mask
            if k=="M3":
                for i,n in enumerate(mask.sum(1).tolist()):
                    if n>2:
                        ww[i,0]=ww[i,n-1]=ww[i,1:n-1].mean()
            if k=="M4":
                for i,n in enumerate(mask.sum(1).tolist()):
                    j=1
                    for end in range(2,n):
                        if end==n-1 or not PIECE[ids[i,end].item()]:
                            ww[i,j:end]=ww[i,j:end].max()
                            j=end
            if k=="M6":
                hiddens=net.states(ids,mask)
                h=net.head(torch.cat([hiddens[j] for j in (12,8,4)],dim=-1))
            result.append(F.normalize((h*ww[:,:,None]).sum(1)))
        yield k,seed,torch.cat(result).numpy()

def decide():
    report=read(ROOT/"sources.json")
    base=read("m25/idf.json")["arms"]["K2"]
    assert set(report["arms"])=={f"M{i}" for i in range(1,7)}
    out={}
    for k,r in report["arms"].items():
        three=k in ("M1","M3","M4")
        assert len(r["seed_means"])==(3 if three else 1)
        delta=r["macro"][0]-base["macro"][0]
        out[k]=dict(delta_from_K2=delta,refit=k=="M6" and r["macro"][0]>=.002,
                    repeat=bool(three and r["advance"] and delta>0))
    print(out)
    save(OUT/"sources_decision.json",dict(source=sha(__file__),input=sha(ROOT/"sources.json"),arms=out))


if __name__=="__main__":
    start=time.monotonic()
    meta,states=fit()
    print("validated",len(states),guard(start),flush=True)
    if sys.argv[1]=="smoke":
        for task in TASKS:
            _,texts,_,_=data(task)
            with np.load(ROOT/f"{task}0.npz") as v:
                for k in (16,64):
                    for name,seed,q in generate(dict(x=v["x"][:k]),states,texts[:k]):
                        assert q.shape==(k,1024)
                        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1.,atol=1e-5)
                    print(task,k,guard(start))
    else:
        screen.evaluate("sources",meta,states,generate)
        decide()
