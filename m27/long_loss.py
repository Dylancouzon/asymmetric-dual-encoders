"""Attribute long-task losses using fixed parents on identical development inputs."""
from pathlib import Path
import tempfile

import numpy as np
import long_docs
from dev import HOME, normalized, bootstrap, SEED, exact, control, read, sha
from generalize import variant, frozen
from linear import bind
from public_words import save


def main(root):
    model=frozen()
    plain=variant(model,True,True)
    fb=variant(model,True)
    delta=bind(root)
    v1=control(False)
    ref=read(Path("m27/linear.json"))
    if ref["private"]!=sha(HOME/"linear.npz"):
        raise ValueError("linear baseline")
    rec=dict(script=sha(__file__),parent=sha("m27/linear.json"),tasks={})
    rng=np.random.default_rng(SEED)
    with np.load(HOME/"linear.npz") as hist:
        for task in long_docs.PINS:
            meta,_,texts,gold=long_docs.data(task)
            d,_=long_docs.matrix(task,meta)
            z=np.stack(list(v1.query_embed(texts,batch_size=64)))
            raw=np.stack([plain.encode(s,True)[-1] for s in texts])
            rows=[fb.encode(s,True) for s in texts]
            base=np.stack([r[-1] for r in rows])
            joint=normalized(base+np.stack([delta(fb,r[1]) for r in rows]))
            means={}
            last=None
            for k,x in dict(v1=z,updated=raw,fallback=base,fallback_plus=joint).items():
                flags,y=exact(x,d,gold)
                if k!="updated":
                    np.testing.assert_array_equal(np.packbits(flags,axis=1),hist[task+"_"+k])
                if last is not None:
                    diff=y-last
                    _,b=bootstrap(task,list(range(len(y))),diff[:,None],rng)
                    means[k]=[float(diff.mean()),*np.percentile(b,[2.5,97.5]).tolist()]
                last=y
            rec["tasks"][task]=means
    print(rec)
    save(Path("m27/long_loss.json"),rec)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=HOME) as folder:
        main(Path(folder))
