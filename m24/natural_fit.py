"""U54. Fit fresh corrections to teacher residuals or just missing directions."""
from pathlib import Path
import time
import numpy as np
from forms_scores import Forms
from public_encoder import normalized,matrix
from natural_input import OUT,STEP,inputs,sha,read,save
from rules import flatten,predict,fit,interpret,ROOT

ARMS = ("even","odd","full","original","outside")


def dependencies():
    return {k:sha(Path("m24")/k) for k in ("natural_fit.py","rules.cpp","rules.py","public_encoder.py",
                                         "forms_scores.py","natural_input.py")}


def load():
    job,rows = inputs()
    worker = read(OUT/"probe.json")
    if worker["job"]!=sha(OUT/"job.json") or worker["agreement"]<.999 or len(worker["parts"])*STEP<len(rows):
        raise ValueError("worker")
    target = np.empty((len(rows),1024),"f")
    for j,h in enumerate(worker["parts"]):
        p = OUT/f"quad{j}.npy"
        if sha(p)!=h:
            raise ValueError("training targets")
        target[j*STEP:(j+1)*STEP] = np.load(p)
    np.testing.assert_allclose(np.linalg.norm(target,axis=1),1.,atol=1.e-5)
    return rows,target,dict(job=job,probe=worker,scripts=dependencies(),lib=sha(ROOT/"rules.dylib"),
                              numpy=np.__version__,files={})


def representations(f,rows):
    expanded = [f.parse(r,[True,True,True,False])[0] for r in rows]
    x = matrix(expanded,f.n+len(f.extra))
    raw = x[:,:f.n]@f.w+x[:,f.n:]@f.extra
    for i,r in enumerate(expanded):
        _,missing = f.model.parse([j for j in r if j<len(f.model.cont)])
        if missing:
            raw[i]+=f.model.adjust(missing)
    return normalized(raw),expanded


def orthogonal(f,r,y,check):
    keys = set(r)
    a = np.stack([f.w[k] if k<f.n else f.extra[k-f.n] for k in sorted(keys)]).astype("d")
    # Project in the small Gram matrix. Fall back to SVD if necessary.
    try:
        with np.errstate(all="ignore"):
            delta = y-a.T@np.linalg.solve(a@a.T,a@y)
        if not np.isfinite(delta).all() or np.max(np.abs(a@delta))>1.e-7:
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        delta = y-a.T@np.linalg.lstsq(a.T,y,rcond=1.e-10)[0]
    if check:
        ref = y-a.T@np.linalg.lstsq(a.T,y,rcond=1.e-10)[0]
        np.testing.assert_allclose(delta,ref,atol=1.e-7)
    return delta


def train():
    start = time.monotonic()
    rows,target,m = load()
    f = Forms()
    m.update(forms=f.fit,table=f.model.meta["table"],parent=sha(Path("work/m24/quad/weighted.safetensors")))
    residual = np.empty_like(target)
    for i in range(0,len(rows),STEP):
        sub = rows[i:i+STEP]
        parent,r = representations(f,sub)
        residual[i:i+STEP] = target[i:i+STEP]-parent
        if i<2*STEP:
            print("parent",i+len(r),time.monotonic()-start,flush=True)
    def save_model(k,seq,y):
        before = time.monotonic()
        x,p = flatten(seq)
        model = fit(y,x,p)
        indices = [0,len(seq)//2,len(seq)-1]
        sample = [seq[j] for j in indices]
        values = predict(model,*flatten(sample))
        for j,s in enumerate(sample):
            np.testing.assert_allclose(values[j],interpret(model,s),atol=1.e-6)
        elapsed = time.monotonic()-before
        print(k,len(seq),elapsed,time.monotonic()-start,flush=True)
        if k=="smoke":
            return
        path = OUT/(k+".npy")
        with path.open("xb") as stream:
            np.save(stream,model)
        m["files"][k] = dict(sha=sha(path),seconds=elapsed,bytes=path.stat().st_size,n=len(seq))
        if time.monotonic()-start>1200:
            raise RuntimeError("budget")
    save_model("smoke",rows[:512],residual[:512])
    save_model("smoke",rows[:4096],residual[:4096])
    for i,k in enumerate(ARMS[:2]):
        save_model(k,rows[i::2],residual[i::2])
    save_model("full",rows,residual)
    for i in range(0,len(rows),STEP):
        y = matrix(rows[i:i+STEP],len(f.model.w))@f.model.w
        target[i:i+STEP] -= normalized(y)
    save_model("original",rows,target)
    del target
    for i,row in enumerate(rows):
        r = f.parse(row,[True,True,True,False])[0]
        residual[i] = orthogonal(f,r,residual[i],i%512==0)
        if i%16384==0:
            print("projected",i,time.monotonic()-start,flush=True)
    save_model("outside",rows,residual)
    save(OUT/"fit.json",dict(m,seconds=time.monotonic()-start))


if __name__=="__main__":
    train()
