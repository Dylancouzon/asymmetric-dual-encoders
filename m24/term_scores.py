"""U56. Score only the exported threshold tests on actual development inputs."""
from pathlib import Path
import numpy as np

from term_features import Features,versions,representations,OUT,WORDS,SHUFFLE,sha,read
from term_fit import ARMS,run,PARAMS
from public_eval import evaluate,TASKS,normalized


def models(rec):
    data = read(OUT/"data.json")
    meta = read(OUT/"model.json")
    if (data["helpers"]!=versions() or data["forms"]!=sha(WORDS/"fit.json")
        or data["weighted"]!=sha(SHUFFLE/"weighted.safetensors") or meta["script"]!=sha("m24/term_fit.py")
        or meta["data"]!=sha(OUT/"data.json") or meta["params"]!=PARAMS):
        raise ValueError("model")
    rec.update(meta=meta,training=data,script=sha(__file__),baseline=sha("m24/u52.json"))
    out = {}
    for k in ARMS:
        p = OUT/(k+".npz")
        if sha(p)!=meta["files"][k]["sha"]:
            raise ValueError("trees")
        with np.load(p) as f:
            out[k] = [(f[f"nodes{j}"],f[f"bias{j}"].item()) for j in range(2)]
    return out


def load(rec):
    model = Features()
    trees = models(rec)
    def encode(task,texts,z):
        raw = [e.ids for e in model.f.model.tok.encode_batch_fast(texts)]
        p,rows = representations(model.f,raw)
        out = {k:p.copy() for k in (*ARMS,"lexical","isolated")}
        for start in range(0,len(rows),2048):
            obs = [model.one(r,v) for r,v in zip(rows[start:start+2048],p[start:start+2048],strict=True)]
            ptr = np.cumsum([0]+[len(a) for a,_,_ in obs])
            x = np.vstack([a for a,_,_ in obs])
            for k,m in trees.items():
                left,right = [run(x,*a).astype("f") for a in m]
                for j,(_,a,b) in enumerate(obs):
                    sl = slice(ptr[j],ptr[j+1])
                    i = j+start
                    u,v = left[sl]@a,right[sl]@b
                    out[k][i] = normalized(p[i]+u+v)
                    if k=="full":
                        out["lexical"][i] = normalized(p[i]+u)
                        out["isolated"][i] = normalized(p[i]+v)
        return dict(trim=p,**out)
    return encode


if __name__=="__main__":
    evaluate("u56",load,[(k,b) for k in (*ARMS,"lexical","isolated") for b in ("trim","v1")]+
        [("full","lexical"),("full","isolated")])
    if read(Path("m24/u52.json"))["paired"]!=sha("m24/u52.npz"):
        raise ValueError("trim")
    with np.load("m24/u56.npz") as m,np.load("m24/u52.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(m[task+"_trim"],b[task+"_trim"])
