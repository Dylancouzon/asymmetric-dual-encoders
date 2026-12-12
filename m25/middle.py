"""Test the two surviving pooled representations on development only."""
import numpy as np
from itertools import combinations
from tokenizers import Tokenizer
from backbone import OUT,Nano,guard
from readout import load,features
from nano import BASE,sha,norm,digest,read
import screen


def fit():
    f,y,_=load()
    m=Nano().eval()
    w=m.head.weight.detach().numpy().astype(float)
    b=m.head.bias.detach().numpy().astype(float)
    inputs=dict(source=sha(__file__),feature_manifest=sha(OUT/"features.json"),
                seeds={},affine={})
    for count in [1,2]:
        for subset in combinations(range(3),count):
            a=np.column_stack([w[:,i*384:(i+1)*384] for i in subset]+[b])
            q,_=np.linalg.qr(a)
            bound=np.linalg.norm(y[16384:]@q,axis=1)
            inputs["affine"]["+".join(str(12-4*i) for i in subset)]=[float(x.mean()) for x in np.split(bound,2)]
    print("affine",inputs["affine"],flush=True)
    residual=y-norm(f["original"])
    fits={}
    for seed in screen.SEEDS:
        rng=np.random.default_rng(seed)
        ix=np.r_[rng.choice(8192,4096,replace=False),8192+rng.choice(8192,4096,replace=False)]
        inputs["seeds"][seed]=digest(ix.tolist())
        for key in ("l6","l8"):
            x=f[key][ix].astype(float)
            mu=x.mean(0)
            std=np.maximum(x.std(0),1e-5)
            z=(x-mu)/std
            v=residual[ix].astype(float)
            bias=v.mean(0)
            w=np.linalg.solve(z.T@z+.1*len(ix)*np.eye(384),z.T@(v-bias))/std[:,None]
            fits[key,seed]=(w,bias-mu@w)
    return inputs,(m.to("mps"),fits)


def generate(z,state,texts):
    m,fits=state
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    rows=[e.ids for e in tok.encode_batch(texts)]
    f=[features(m,rows[i:i+32]) for i in range(0,len(rows),32)]
    np.testing.assert_allclose(norm(np.vstack([r["original"] for r in f])),z["x"],atol=1e-5)
    for (k,seed),(w,b) in fits.items():
        yield k,seed,norm(z["x"]+np.vstack([r[k] for r in f])@w+b)


if __name__=="__main__":
    screen.evaluate("middle",*fit(),generate)
