"""Independent checks on training-only document selection and row alignment."""
import numpy as np
from nano import read,sha,save,digest,fit_inputs,raw,session,norm
from scaled import bank,OUT


if __name__=="__main__":
    r=read(OUT/"mine-25.json")
    assert r["sha"]==sha(OUT/"mine-25.npz") and r["source"]==sha("m25/scaled.py")
    gen=np.random.default_rng(251213)
    excluded=set(gen.permutation(65536)[:10240])|set(65536+gen.permutation(65536)[:10240])
    rng=np.random.default_rng(25)
    choices=[]
    for lo in (0,65536):
        choices.extend(rng.choice([i for i in range(lo,lo+65536) if i not in excluded],16384,replace=False))
    indices=rng.permutation(choices)
    assert digest(indices.tolist())==r["ix"] and not set(indices)&excluded
    docs,h=bank()
    assert h==r["bank"]
    ids,ptr,mats=fit_inputs()
    chosen=np.random.default_rng(251218).choice(len(indices),128,replace=False)
    rows=[ids[ptr[i]:ptr[i+1]] for i in indices[chosen]]
    x=norm(raw(session(),rows)[0])
    rec=dict(source=sha(__file__),bank=r["sha"],rows=digest(chosen.tolist()),verified=0,boundary=0)
    with np.load(OUT/"mine-25.npz") as z:
        for j,k in enumerate(chosen):
            i=indices[k]
            y=mats[i//4096][i%4096]
            src=int(i>=65536)
            main=docs[src]@y
            other=docs[1-src]@y
            nano=docs[src]@x[j]
            for scores,cols,n in [(main,z["J2"][k],16),(other,z["J4"][k],16),
                                   (main,z["J3"][k,:8],8),(nano,z["J3"][k],8)]:
                expected=np.argsort(-scores,kind="stable")[:n]
                assert len(set(cols))==len(cols)
                if not set(expected)<=set(cols):
                    rec["boundary"]+=1
                    assert np.sort(scores[cols])[-n]>=scores[expected[-1]]-2e-6
                    assert all(scores[c]<=scores[expected[-1]]+2e-6 for c in set(expected)-set(cols))
            rec["verified"]+=1
        assert np.isfinite(z["J6"]).all() and .5<=z["J6"].min()<=z["J6"].max()<=2
    print(rec)
    save(OUT/"mining_audit.json",rec)
