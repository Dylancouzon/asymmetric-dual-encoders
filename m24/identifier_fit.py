"""G3. Predict an isolated alphanumeric's teacher residual from component rows."""
import time
from pathlib import Path
import hashlib
import numpy as np
import identifier_probe as p
from public_table import design,solve,quant
from public_encoder import normalized,weights
from public_words import BASE,N,read,sha,save
from forms import inputs,OUT
from fastzero_test import control
import prepare,forums

FILE = Path("m24/identifier_fit.json")


def fit(model):
    job,ptr,ids,cat = inputs()
    ref = read(OUT/"receipt.json")
    if ref["job"]!=sha(OUT/"job.json") or job["data"]!=read(Path("m24/d20.json"))["u48"]:
        raise ValueError("training provenance")
    keep = np.where(cat<=1)[0]
    labels = model.tok.decode_batch([ids[ptr[k]:ptr[k+1]].tolist() for k in keep])
    selected = np.asarray([k for k,s in zip(keep,labels,strict=True)
                           if s not in ("s3","k8s") and s.isascii() and s.isalnum()
                           and not s.isalpha() and not s.isdigit()])
    index = np.argsort(np.argsort(np.diff(ptr),kind="stable"))[selected]
    y = np.empty((len(selected),1024),"f")
    for i in np.unique(index//8192):
        path = OUT/f"quad{i}.npy"
        if sha(path)!=ref["parts"][i]:
            raise ValueError("target")
        mask = index//8192==i
        y[mask] = np.load(path)[index[mask]%8192]
    np.testing.assert_allclose(np.linalg.norm(y,axis=1),1.,atol=1.e-5)
    count,x = design(ptr,ids,N)
    w = weights(BASE/"model.safetensors")
    y -= normalized(count[selected]@w+w[101]+w[102])
    x = x[selected]
    support = np.unique(x.indices)
    beta,info = solve(x[:,support],y)
    q,s = quant(beta)
    rows = np.zeros((2*N,1024),"f")
    rows[support] = q*s[:,None]
    return rows,dict(n=len(selected),support=len(support),solver=info,worker=sha(OUT/"receipt.json"),
                     keys=hashlib.sha256(selected.tobytes()).hexdigest(),codes=hashlib.sha256(q.tobytes()+s.tobytes()).hexdigest())


def main():
    start = time.monotonic()
    full = p.g.frozen()
    rows,fit_info = fit(full)
    original = read(p.P)
    if sha(p.__file__)!=original["source"]:
        raise ValueError("probe")
    result = dict(source=sha(__file__),probe=sha(p.P),fit=fit_info,tasks={})
    print("fit",fit_info["n"],fit_info["support"],time.monotonic()-start,flush=True)
    for task in p.ev.TASKS:
        d,_,_,_,meta = p.ev.load_task(task)
        ref,orig,_ = p.ev.receipt(task)
        if orig!=meta or original["tasks"][task]["ref"]!=ref:
            raise ValueError("documents")
        docs = (forums.forum if task in forums.FORUMS else prepare.dataset)(task)[0]
        family,keys,labels = next(p.cases(docs,full.tok))
        parent = original["tasks"][task][family]
        if family!="mixed" or p.digest([keys,labels])!=parent["identity"]:
            raise ValueError("order")
        before,after,gold = [],[],[]
        for text,g in zip(keys,labels,strict=True):
            v,ids,*_ = full.encode(text,True)
            x = ids[1:-1]
            if any(i>=N for i in x):
                continue
            delta = rows[x].mean(0)+.5*(rows[N+x[0]]-rows[N+x[-1]])
            before.append(v)
            after.append(normalized(v+delta))
            gold.append(g)
        if len(gold)!=parent["miss"]["n"]:
            raise ValueError("partition")
        row = result["tasks"][task] = dict(n=len(gold))
        for k,a in (("full",before),("predict",after)):
            flags,scores = p.exact(np.stack(a),d,gold)
            row[k] = dict(hit10=int(flags.any(1).sum()),mean=float(scores.mean()),
                          packed=np.packbits(flags,axis=1).tobytes().hex())
        if row["full"]!=parent["miss"]["full"]:
            raise ValueError("reference")
        print(task,len(gold),[(row[k]["hit10"],row[k]["mean"]) for k in ("full","predict")],flush=True)
    result["seconds"] = time.monotonic()-start
    save(FILE,result)


if __name__=="__main__":
    main()
