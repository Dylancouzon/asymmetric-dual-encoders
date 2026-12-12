"""U56. Shallow scalar tree predictors for two coefficients per active term."""
from pathlib import Path
import time
import numpy as np
from term_features import OUT,STEP,SEED,sha,read,save,versions,WORDS,SHUFFLE

ARMS = ("even","odd","full")
PARAMS = dict(max_iter=64,max_depth=6,max_leaf_nodes=31,min_samples_leaf=128,learning_rate=.1,
              l2_regularization=1.,early_stopping=False,random_state=SEED,categorical_features=None)
NODE = np.dtype([("key","i4"),("left","i4"),("right","i4"),("value","f8")])


def data():
    meta = read(OUT/"data.json")
    if (meta["helpers"]!=versions() or meta["forms"]!=sha(WORDS/"fit.json") or
        meta["weighted"]!=sha(SHUFFLE/"weighted.safetensors") or len(meta["shards"])*STEP!=meta["n"]):
        raise ValueError("parent")
    xy = []
    for j,h in enumerate(meta["shards"]):
        p = OUT/f"term{j*STEP}.npz"
        if sha(p)!=h["sha"] or sha(OUT/"input.json")!=h["stamp"]:
            raise ValueError("input")
        with np.load(p) as f:
            xy.append(tuple(f[k] for k in ("x","y","half")))
    x,y,half = (np.concatenate(a) for a in zip(*xy))
    if (len(x)!=meta["terms"] or len(x)!=len(half) or y.shape!=(len(x),2)
        or not all(np.isfinite(k).all() for k in (x,y))):
        raise ValueError("data")
    return x,y,half


def export(model):
    nodes = np.zeros((model.n_iter_,2*PARAMS["max_leaf_nodes"]-1),dtype=NODE)
    for i,(tree,) in enumerate(model._predictors):
        s = tree.nodes
        dest = nodes[i,:len(s)]
        if np.any(s["is_categorical"]):
            raise ValueError("categorical")
        leaf = s["is_leaf"].astype(bool)
        dest["key"] = np.where(leaf,-1,s["feature_idx"])
        dest["value"] = np.where(leaf,s["value"],s["num_threshold"])
        dest["left"],dest["right"] = s["left"],s["right"]
    return nodes,float(model._baseline_prediction.item())


def run(x,nodes,bias):
    if not np.isfinite(x).all():
        raise ValueError("features")
    v = np.full(len(x),bias,dtype="d")
    row = np.arange(len(x))
    for tree in nodes:
        k = np.zeros(len(x),"i4")
        for _ in range(PARAMS["max_depth"]):
            key = tree["key"][k]
            left = x[row,key]<=tree["value"][k]
            k = np.where(key<0,k,np.where(left,tree["left"][k],tree["right"][k]))
        if np.any(tree["key"][k]>=0):
            raise ValueError("leaf")
        v += tree["value"][k]
    return v


def train():
    from sklearn.ensemble import HistGradientBoostingRegressor
    import sklearn
    start = time.monotonic()
    x,y,half = data()
    print("shape",x.shape,flush=True)
    meta = dict(script=sha(__file__),data=sha(OUT/"data.json"),params=PARAMS,files={},sklearn=sklearn.__version__)
    for n in (512,8192):
        m = HistGradientBoostingRegressor(**PARAMS).fit(x[:n],y[:n,0])
        np.testing.assert_allclose(m.predict(x[:n]),run(x[:n],*export(m)),atol=1.e-11,rtol=0.)
        print("smoke",n,time.monotonic()-start,flush=True)
    for i,arm in enumerate(ARMS):
        mask = half==i if i<2 else np.ones(len(x),bool)
        path = OUT/(arm+".npz")
        test = np.flatnonzero(~mask if i<2 else mask)[::32]
        saved = {}
        stats = []
        for k in range(2):
            m = HistGradientBoostingRegressor(**PARAMS).fit(x[mask],y[mask,k])
            nodes,bias = export(m)
            guess = run(x[test],nodes,bias)
            np.testing.assert_allclose(guess,m.predict(x[test]),atol=1.e-11,rtol=0.)
            saved["nodes"+str(k)] = nodes
            saved["bias"+str(k)] = np.array(bias)
            if i<2:
                pred = m.predict(x[~mask])
                err = np.mean((pred-y[~mask,k])**2)
                stats.append(float(1-err/y[~mask,k].var(dtype="d")))
            print(arm,k,stats,time.monotonic()-start,flush=True)
            if time.monotonic()-start>1500:
                raise RuntimeError("budget")
        with path.open("xb") as f:
            np.savez(f,**saved)
        meta["files"][arm] = dict(sha=sha(path),bytes=path.stat().st_size,r2=stats)
    save(OUT/"model.json",dict(meta,seconds=time.monotonic()-start))


if __name__=="__main__":
    train()
