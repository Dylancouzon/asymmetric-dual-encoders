"""Independent decoded arithmetic, thread checks and exact comparisons."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

from dev import evaluate,normalized,sha,read,HOME,TASKS,bootstrap,SEED,summary,receipt
from packed import KINDS,Query,ROOT,N
from characters import design


def four(a,scale):
    x=a.reshape(-1,16,32)
    return ((np.concatenate((x&15,x>>4),2).astype("f")-7)*scale.reshape(-1,16,1)).reshape(-1,1024)


def reference(model,text):
    a=model.arrays
    ids=model.tok.encode(text).ids
    def row(k):
        if model.model.width==8:
            return a["table"][k]*a["scale"][k]
        return four(a["table"][k],a["scale"][k])[0]
    def raw(seq):
        return row(101)+row(102)+sum((np.sqrt(v)*row(k) for k,v in Counter(seq).items()),np.zeros(1024))
    count=Counter(ids[1:-1])
    pool=raw(ids[1:-1])
    norm=np.linalg.norm(pool)
    delta=np.zeros(1024)
    if count:
        u=normalized(np.stack([row(k) for k in count]).astype("d"))
        overlap=(u@u.T).sum(1)-1
        w=np.maximum(-1,-overlap*min(1,12/len(u))/3)
        delta=(w*np.sqrt(list(count.values())))@np.stack([row(k) for k in count])/norm
    groups=[]
    for k in ids[1:-1]:
        if groups and model.tok.id_to_token(k).startswith("##"):
            groups[-1].append(k)
        else:
            groups.append([k])
    extra=np.zeros(1024)
    for tokens,c in Counter(map(tuple,groups)).items():
        if not 2<=len(tokens)<=32:
            continue
        word="".join(model.tok.id_to_token(k).removeprefix("##") for k in tokens)
        if not word.isascii() or not word.isalnum() or not 2<=len(word)<=32:
            continue
        scale=np.linalg.norm(raw(tokens))*np.sqrt(c)
        if word.isalpha() and len(word)>=4:
            name="codes","steps","mapping"
            target=pool
        elif model.cross:
            name="cross","cross_scale","index"
            scale/=norm
            target=extra
        else:
            continue
        p,s,m=(a[k] for k in name)
        def add(k,v):
            if m[k]>=0:
                target[:]+=scale*v*four(p[m[k]],s[m[k]])[0]
        add(N+tokens[0],.5)
        add(N+tokens[-1],-.5)
        for j,k in enumerate(tokens):
            add(k,1/len(tokens))
            if m is a.get("index") and "axes" in a:
                other=a["axes"][list(tokens[:j]+tokens[j+1:])].mean(0)
                for b,value in enumerate(other):
                    add((2+b)*N+k,.5*value/len(tokens))
    x=normalized(normalized(pool)+delta)
    if model.cross:
        x=normalized(x+extra)
    if model.char and 0<len(count)<=32:
        z=design([text])[1]
        x=normalized(x+z.data@four(a["chars"][z.indices],a["char_steps"][z.indices]))
    return x


def test(model):
    texts=["","?","a b","2007 2007 1234 foo333","arbitrarily unpronounceablex",
           "k2w 9999 serial 3b","測試 😀 café","a"*600,"word "*600,
           "🟢"*2048,"[CLS] [SEP] test","\x00","000x "*255,"How can I find a replacement e13?"]
    texts+=[" ".join(model.tok.id_to_token(i) for i in range(2100,2100+n)) for n in (31,32,33)]
    values=np.stack(list(model.query_embed(texts)))
    if not np.isfinite(values).all():
        raise ValueError("nonfinite")
    np.testing.assert_allclose(np.linalg.norm(values,axis=1),1,atol=1.e-5)
    with ThreadPoolExecutor(4) as pool:
        duplicate=np.stack(list(pool.map(model.encode,texts*4)))
    np.testing.assert_array_equal(duplicate,np.tile(values,(4,1)))
    truth=np.stack([reference(model,s) for s in texts])
    err=float(abs(values-truth).max())
    print(model.kind,"max coordinate difference",err)
    np.testing.assert_allclose(values,truth,atol=2.e-6,rtol=0)
    return err


def main():
    models={k:Query(k) for k in KINDS}
    meta=dict(manifest=read(ROOT/"manifest.json"),check=sha(__file__),
              parity={k:test(m) for k,m in models.items()})
    def encode(texts,z):
        return {k:np.stack(list(m.query_embed(texts))) for k,m in models.items()}
    extra=[("hybrid","lite"),("small","hybrid"),("codes","lite"),("tiny","codes"),
           ("joint","codes"),("add","lite"),("add","codes"),("lean","add"),("plus","add"),("joint","plus")]
    evaluate("packed",encode,meta,extra,extra=True)


if __name__=="__main__":
    main()
