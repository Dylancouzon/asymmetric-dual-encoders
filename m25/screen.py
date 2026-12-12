"""Exploratory absolute nDCG@10 changes. Never load confirmation data."""
import time
import numpy as np
from nano import ROOT, read, save, digest, sha, norm
from development import TASKS, data, score

SEEDS = [25,26,27]


def fits():
    inputs = {}
    state = {}
    for seed in SEEDS:
        path = ROOT/f"fit{seed}.npz"
        with np.load(path) as f:
            x,y,idx = f["x"],f["y"],f["idx"]
        rng = np.random.default_rng(seed)
        expected = np.r_[rng.choice(65536,4096,replace=False),65536+rng.choice(65536,4096,replace=False)]
        np.testing.assert_array_equal(np.sort(idx),np.sort(expected))
        for a in [x,y]:
            assert a.shape==(8192,1024)
            np.testing.assert_allclose(np.linalg.norm(a,axis=1),1.,atol=1e-5)
        inputs[seed] = dict(fit=sha(path),indices=digest(idx.tolist()),rows=len(idx))
        mu = x.mean(0)
        diff = y-x
        bias = diff.mean(0)
        c = x-mu
        weights = {l:np.linalg.solve(c.T@c+l*np.eye(1024),c.T@(diff-bias)) for l in (5,50)}
        state[seed] = (mu,bias,weights)
    return inputs,state


def variants(z,state,texts):
    x = z["x"].astype(float)
    for power in [.85,1.15]:
        yield f"power{power}",0,norm(np.sign(x)*np.abs(x)**power)
    for scale in [-1,1]:
        yield f"ends{scale+1}",0,norm(z["sums"].astype(float)+scale*z["ends"])
    for seed,(mu,bias,w) in state.items():
        for factor in [.5,1.]:
            yield f"center{factor}",seed,norm(x-factor*mu)
        yield "bias",seed,norm(x+bias)
        for l,m in w.items():
            yield f"ridge{l}",seed,norm(x+bias+(x-mu)@m)


def bootstrap(group,delta,rng):
    group = np.unique(group,return_inverse=True)[1]
    sizes = np.bincount(group)
    total = np.zeros((len(sizes),delta.shape[1]))
    np.add.at(total,group,delta)
    out = []
    for _ in range(100):
        sample = rng.integers(len(sizes),size=(100,len(sizes)))
        out.append(total[sample].sum(1)/sizes[sample].sum(1)[:,None])
    return len(sizes),np.vstack(out)


def estimate(point,draws):
    return [float(point),*np.percentile(draws,[2.5,97.5]).tolist()]


def evaluate(tag,inputs,state,generate):
    rng = np.random.default_rng(251212)
    start = time.monotonic()
    result = dict(scope="adaptive development only",source=sha(__file__),training=sha("m24/u56.json") if tag=="screen" else inputs["source"],
                  inputs=inputs,draws=10000,seed=251212,tasks={},arms={})
    boot,points,records = [],[],{}
    for task in TASKS:
        d,texts,gold,meta = data(task)
        path = ROOT/f"{task}0.npz"
        base = read(path.with_suffix(".json"))
        assert meta==base["inputs"] and base["raw"]==sha(path) and base["source"]==sha("m25/development.py")
        z = np.load(path)
        original,rec = score(z["x"],d,gold)
        assert rec["ranking"]==base["ranking"] and np.array_equal(original,z["y"])
        table = dict(baseline=base,variants={})
        delta = {}
        for name,seed,q in generate(z,state,texts):
            if time.monotonic()-start>600:
                raise RuntimeError("screen cap")
            y,record = score(q,d,gold)
            table["variants"].setdefault(name,{})[seed]=record
            records[f"{task}_{name}_{seed}"]=y-original
            delta.setdefault(name,[]).append(y-original)
            print(task,name,seed,round((y-original).mean(),6),round(time.monotonic()-start,2),flush=True)
        group = [g[0] for g in gold] if task=="squad" else np.arange(len(gold))
        matrix = np.stack([np.mean(rows,axis=0) for rows in delta.values()],axis=1)
        table["groups"],b = bootstrap(group,matrix,rng)
        result["tasks"][task]=table
        boot.append(b)
        points.append(matrix.mean(0))
        for j,(name,rows) in enumerate(delta.items()):
            arm = result["arms"].setdefault(name,{})
            arm[task]=estimate(points[-1][j],b[:,j])
            arm[task+"_seeds"]=np.mean(rows,axis=1).tolist()
    for j,(name,arm) in enumerate(result["arms"].items()):
        arm["macro"]=estimate(np.mean(points,axis=0)[j],np.mean(boot,axis=0)[:,j])
        means = np.mean([arm[t+"_seeds"] for t in TASKS],axis=0)
        arm["seed_means"]=means.tolist()
        arm["seed_sd"]=float(np.std(means,ddof=1)) if len(means)>1 else None
        arm["advance"]=bool(arm["macro"][0]>=.003 and min(arm[t][0] for t in TASKS)>=0 and min(means)>0)
        print(name,arm["macro"],arm["advance"],flush=True)
    dest = ROOT/("delta.npz" if tag=="screen" else f"{tag}_delta.npz")
    with dest.open("xb") as f:
        np.savez_compressed(f,**records)
    result["paired"]=sha(dest)
    save(ROOT/f"{tag}.json",result)


if __name__=="__main__":
    evaluate("screen",*fits(),variants)
