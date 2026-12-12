"""B3 private replay to aggregate-only receipts. Read no source queries or judgments."""
import sys
import numpy as np
from b3_run import ARMS,OUT,ROOT,check,read,save,sha,sources,ix,ex

PAIRS = ((2,0),(1,0),(2,1))
KEYS = [ARMS[i]+"_minus_"+ARMS[j] for i,j in PAIRS]
DRAWS,SEED = 5000,20261212


def paired(y,group,rng):
    """Return the three paired contrasts sampled jointly, preserving query weights."""
    _,inv = np.unique(group,return_inverse=True)
    size = np.bincount(inv)
    delta = np.stack([y[i]-y[j] for i,j in PAIRS],axis=1)
    totals = np.zeros((len(size),3))
    np.add.at(totals,inv,delta)
    sample = []
    for _ in range(DRAWS//50):
        picks = rng.integers(len(size),size=(50,len(size)))
        sample.append(totals[picks].sum(1)/size[picks].sum(1)[:,None])
    return np.vstack(sample)


def stats(means,draws):
    out = dict(means=dict(zip(ARMS,means.tolist(),strict=True)))
    for j,(a,b) in enumerate(PAIRS):
        out[KEYS[j]] = [float(means[a]-means[b])]
        if draws is not None:
            out[KEYS[j]].extend(np.percentile(draws[:,j],[2.5,97.5]).tolist())
    return out


def group_means(y,mask):
    n = int(mask.sum())
    disclose = n>=10 and (n==len(mask) or len(mask)-n>=10)
    return dict(n=n,**(stats(y[:,mask].mean(1),None) if disclose else {}))


def corpus(folder,name,src,rng,interval=True):
    path = folder/(name+".json")
    rec = read(path)
    ready = read(folder/(name+".ready"))
    p = folder/(name+".npz")
    check(rec["task"]==name==ready["task"] and rec["inputs"]==src and ready==rec["identity"]
          and rec["paired"]==sha(p),"input receipt")
    with np.load(p,allow_pickle=False) as f:
        y = f["score"]
        n = ready["n"]
        check(y.shape==(3,n) and np.isfinite(y).all() and y.min()>=0 and y.max()<=1+1e-12
              and rec["audit"]["queries"]==n,"score coverage")
        means = y.mean(1)
        np.testing.assert_allclose(means,rec["audit"]["mean_ndcg"],rtol=0,atol=1e-12)
        groups = f["group"]
        hit,long,train,dev = (f[k] for k in ("hit","long","train","dev"))
        check(groups.shape==(n,) and all(v.dtype==np.bool_ and v.shape==(n,) for v in (hit,long,train,dev)),
              "partitions")
        idx = f["idx"]
        check(idx.shape==(3,n,10) and rec["audit"]["documents"]==ready["index"]["count"],"ranks")
        np.testing.assert_array_equal(idx[1,~hit|long],idx[2,~hit|long])
        draws = paired(y,groups,rng) if interval else None
        diagnostic = {}
        for j,(a,b) in enumerate(PAIRS):
            diff = y[a]-y[b]
            diagnostic[KEYS[j]] = dict(wins=int((diff>0).sum()),losses=int((diff<0).sum()),
                ties=int((diff==0).sum()),changed_top_tens=int((idx[a]!=idx[b]).any(1).sum()))
        cohorts = {k:group_means(y,mask) for k,mask in {
            "hit":hit,"miss":~hit,"long":long,"train":train,"dev":dev,
            "outside_train_and_dev":~(train|dev)}.items()}
        details = dict(queries=n,documents=rec["audit"]["documents"],groups=len(np.unique(groups)),
                       no_positive=rec["no_positive"],diagnostic=diagnostic,cohorts=cohorts,
                       checks=dict(sampled=len(rec["audit"]["sampled"]),error=rec["audit"]["ndcg_max_abs_error"]),
                       identity=ready,receipt=sha(path),paired=rec["paired"],**stats(means,draws))
        return details,means,draws


def combine(rows):
    means = np.mean([r[1] for r in rows],axis=0)
    draws = np.mean([r[2] for r in rows],axis=0) if all(r[2] is not None for r in rows) else None
    out = stats(means,draws)
    out["queries"] = sum(r[0]["queries"] for r in rows)
    out["documents"] = sum(r[0]["documents"] for r in rows)
    out["cohorts"] = {}
    for k in rows[0][0]["cohorts"]:
        cells = [r[0]["cohorts"][k] for r in rows]
        if all("means" in cell for cell in cells):
            m = np.mean([[cell["means"][arm] for arm in ARMS] for cell in cells],axis=0)
            out["cohorts"][k] = dict(n=sum(x["n"] for x in cells),**stats(m,None))
    return out


def report(suite):
    folder = OUT/suite
    src = sources(suite)
    if suite=="known":
        names = ix.NAMES
    else:
        import b3_embed
        names = b3_embed.names()
    rng = np.random.default_rng(SEED)
    import b3_arguana
    data = {k:corpus(folder,k,b3_arguana.sources() if k=="arguana" else src,rng,
                     interval="nevir" not in k.lower()) for k in names}
    rows = {k:v[0] for k,v in data.items()}
    if suite=="known":
        src["arguana_override"] = b3_arguana.sources()["files"]["b3_arguana.py"]
        check(len(data)==21 and sum(v["queries"] for v in rows.values())==30373 and
              sum(v["documents"] for v in rows.values())==4316260,"complete inventory")
        rows["cqadupstack"] = combine([data[k] for k in ex.FORUMS])
    return dict(suite=suite,script=sha(__file__),seed=SEED,draws=DRAWS,inputs=src,results=rows)


def test():
    y = np.array([[0,0,0],[1,1,0],[.5,.5,1.]])
    a = paired(y,[0,0,1],np.random.default_rng(SEED))
    np.testing.assert_allclose(a[:,0]-a[:,1],a[:,2],rtol=0,atol=1e-15)
    np.testing.assert_allclose(np.unique(a[:,0]),[.5,2/3,1.])
    item = (dict(queries=3,documents=3,cohorts={}),y.mean(1),a)
    check(combine([item,item])["compact_minus_v1"]==[2/3,.5,1.],"combination")
    print("Paired cluster resampling and task aggregation passed")


if __name__=="__main__":
    if sys.argv[1:]==["test"]:
        test()
    else:
        suite = sys.argv[1]
        check(suite in ("known","external"),"suite")
        rec = report(suite)
        out = ROOT/f"b3_{suite}_scores.json"
        if len(sys.argv)==2:
            save(out,rec)
        check(read(out)==rec,"summary changed")
        for k,r in rec["results"].items():
            print(k,r["queries"],np.round(r["compact_minus_v1"],5),np.round(r["compact_minus_full"],5))
