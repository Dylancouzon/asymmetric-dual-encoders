"""Why do independent per-term means overcount the shared target? U54 only."""
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from public_encoder import normalized,matrix,weights
from natural_fit import load
from public_words import N,BASE,save,sha


def main():
    rows,t,_=load()
    rows,y=rows[::4],t[::4].copy()
    y-=normalized(matrix(rows,N)@weights(BASE/"model.safetensors"))
    # R5 feature for each distinct piece is 1/sqrt(n_unique).
    keys=[np.unique(r[1:-1]) for r in rows]
    size=np.array(list(map(len,keys)))
    x=csr_matrix((np.repeat(size.astype("f")**-.5,size),np.concatenate(keys),
                  np.cumsum(np.r_[0,size])),shape=(len(rows),N))
    train,test=x[::2],x[1::2]
    reg=train.multiply(train).sum(0).A1[:,None]+8
    mu=y[::2].mean(0)
    def energy(a):
        return float(np.square(a).sum(axis=1).mean(dtype="d"))
    result=dict(script=sha(__file__),parent=sha("m27/context.json"),n=test.shape[0],
                target=energy(y[1::2]),mean=energy(mu[None,:]),arms={})
    for key,bias in (("raw",0.),("centered",mu)):
        pred=test@((train.T@(y[::2]-bias))/reg)+bias
        result["arms"][key]=dict(prediction=energy(pred),error=energy(pred-y[1::2]),
                                 mean_projection=float((pred@mu).mean()/(mu@mu)))
    print(result)
    save(Path("m27/energy.json"),result)


if __name__=="__main__":
    main()
