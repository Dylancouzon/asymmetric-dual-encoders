"""Repeat the K2 pilot with independent training row selections."""
from collections import Counter
import numpy as np
import torch
from pooling import Pool,inputs,contextual,tensors,PIECE,TOK,OUT
from nano import ROOT,read,save,sha,digest,session
import screen


def fit():
    pilot=read(ROOT/"pooling.json")
    assert pilot["inputs"]["source"]==sha("m25/pooling.py")
    required=[k for k,v in pilot["arms"].items() if k not in ("K1","K3") and v["macro"][0]>=.002]
    assert required==["K2"],required
    rec=dict(source=sha(__file__),pilot=sha(ROOT/"pooling.json"),seeds={})
    states={}
    for seed in (25,26,27):
        rows,_,_,bank=inputs(seed)
        counts=Counter(int(i) for row in rows for i in set(row))
        freq=np.asarray([counts[i] for i in range(30522)])
        idf=1+np.log((len(rows)+1)/(freq+1))
        w=np.sqrt(idf/np.median(idf)).astype(np.float32)
        w[[101,102]]=1
        assert np.all((w>0)&np.isfinite(w))
        gate=Pool("K2",w)
        if seed==25:
            path=OUT/"K2.pt"
            assert sha(path)==pilot["inputs"]["arms"]["K2"]["weights"]
            assert torch.equal(gate.idf,torch.load(path,map_location="cpu",weights_only=True)["idf"])
        with (OUT/f"idf-{seed}.npy").open("xb") as f:
            np.save(f,w)
        rec["seeds"][seed]=dict(bank=bank["bank"],rows=bank["order"],count=digest(freq.tolist()),
                                table=sha(OUT/f"idf-{seed}.npy"),seen=int((freq>0).sum()),
                                quantiles=np.quantile(w,[0,.5,1]).tolist())
        states[seed]=gate
    return rec,states


@torch.no_grad()
def generate(z,states,texts):
    rows=[v.ids for v in TOK.encode_batch(texts)]
    s=session()
    items=[tensors(rows[i:i+32],contextual(rows[i:i+32],s)) for i in range(0,len(rows),32)]
    for seed,gate in states.items():
        result=torch.cat([gate(*args) for args in items]).numpy()
        check=[]
        for ids,mask,h,_ in items:
            for a,b,c in zip(ids.numpy(),mask.numpy(),h.numpy(),strict=True):
                y=np.average(c[b].astype(float),axis=0,weights=gate.idf.numpy()[a[b]].astype(float))
                check.append(y/np.linalg.norm(y))
        np.testing.assert_allclose(result,np.asarray(check),atol=1e-5,rtol=0)
        yield "K2",seed,result


if __name__=="__main__":
    screen.evaluate("idf",*fit(),generate)
    r=read(ROOT/"idf.json")
    original=read(ROOT/"pooling.json")
    with np.load(ROOT/"idf_delta.npz") as a,np.load(ROOT/"pooling_delta.npz") as b:
        for task in ("squad","esci"):
            k=f"{task}_K2_25"
            assert np.array_equal(a[k],b[k])
            assert r["tasks"][task]["variants"]["K2"]["25"]==original["tasks"][task]["variants"]["K2"]["25"]
    assert len(r["arms"]["K2"]["seed_means"])==3
    print(r["arms"]["K2"])
