"""R1 term fits with supervision from token anchor scores."""
import hashlib
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from dev import evaluate, Pieces, normalized, sha, read
from natural_fit import load
from prepare import get_vectors
from public_encoder import matrix
from public_words import N
from term_fit import PARAMS, export, run

ARMS = ("vector", "margin", "scaled")


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view("u1")).hexdigest()


def mine(doc, z, y):
    q = np.concatenate([z, y])
    scores = q @ doc.T
    best = np.argpartition(scores, -24, axis=1)[:, -24:]
    return [np.union1d(a, b) for a, b in zip(*np.split(best, 2), strict=True)]


def matched(t, s):
    return t * (np.linalg.norm(s)/np.linalg.norm(t))


def labels(doc, z, y, basis, check):
    centered = doc.astype("d")
    centered -= centered.mean(0)
    s, t = centered @ z, centered @ y
    if min(np.linalg.norm(t), np.linalg.norm(s)) < 1.e-8:
        return None
    x = centered @ basis.T
    g = x.T @ x
    ridge = .25 * np.trace(g) / len(g)
    if ridge <= 0:
        raise ValueError("zero design")
    v = matched(t, s)
    rhs = np.stack([t-s, v-s], axis=1)
    system = g + ridge*np.eye(len(g))
    sol = np.linalg.solve(system, x.T @ rhs)
    if check:
        t2 = 2*t + .5
        np.testing.assert_allclose(matched(t2-t2.mean(), s), v, atol=1.e-9)
        ref = np.linalg.lstsq(np.vstack([x, np.sqrt(ridge)*np.eye(len(g))]),
                              np.vstack([rhs, np.zeros((len(g), 2))]), rcond=None)[0]
        np.testing.assert_allclose(sol, ref, atol=1.e-8)
    return sol.T.reshape(2, 2, -1).transpose(0, 2, 1).astype("f")


def predict(models, obs, z):
    out = {name:z.copy() for name in models}
    if not obs:
        return out
    x = np.vstack([h for _,h,_,_,_ in obs])
    for name, trees in models.items():
        c = np.stack([run(x,*tree) for tree in trees]).astype("f")
        offset = 0
        for i,_,a,b,_ in obs:
            l,r = c[:, offset:offset+len(a)]
            out[name][i] = normalized(z[i] + l@a + r@b)
            offset += len(a)
    return out


def main():
    start = time.monotonic()
    raw, targets, _ = load()
    rows, y = raw[::8], targets[::8].copy()
    del raw, targets
    p = Pieces().setup()
    docs, info = get_vectors("lex_doc")
    if info != read(Path("m27/context.json"))["meta"]["probes"] or len(docs) != N:
        raise ValueError("anchor provenance")
    doc = docs[999:]
    meta = dict(source=sha(__file__), helpers={k:sha(k) for k in (
        "m27/pieces.py","m24/natural_fit.py","m24/term_features.py","m24/term_fit.py",
        "m24/public_encoder.py","m24/public_words.py","m24/prepare.py")},
        rows=digest(np.concatenate(rows)), lengths=digest(np.array(list(map(len,rows)))),
        targets=digest(y), anchors=info, sklearn=sklearn.__version__, params=PARAMS)
    end = len(rows)-512
    x, values, skipped = [], [], 0
    for startrow in range(0, end, 128):
        batch = rows[startrow:startrow+128]
        target = y[startrow:startrow+128]
        z = normalized(matrix(batch,N)@p.w)
        mined = mine(doc,z,target)
        for i,h,a,b,base in p.batch(batch,target):
            other = labels(doc[mined[i]], z[i], target[i], np.vstack([a,b]), i==0)
            if other is None:
                skipped += 1
                continue
            x.append(h)
            values.append(np.concatenate([base[None], other], axis=0))
        if startrow in (0,896,end-128):
            print("labels",startrow+128,time.monotonic()-start)
    meta.update(train=len(x), constant=skipped, ineligible=end-len(x)-skipped)
    x = np.vstack(x)
    values = np.concatenate(values,axis=1)
    if not np.isfinite(values).all():
        raise ValueError("training")
    models, meta["weights"] = {}, {}
    for name, pair in zip(ARMS,values,strict=True):
        trees = models[name] = []
        for target in pair.T:
            fit = HistGradientBoostingRegressor(**PARAMS).fit(x,target)
            tree = export(fit)
            np.testing.assert_allclose(run(x[:512],*tree),fit.predict(x[:512]),atol=1.e-10)
            trees.append(tree)
            del fit
        meta["weights"][name] = [(digest(nodes),bias) for nodes,bias in trees]
        print("fit",name,len(x),time.monotonic()-start)
    del x, values
    batch = rows[end:]
    z = normalized(matrix(batch,N)@p.w)
    obs = list(p.batch(batch))
    predicted = dict(v1=z,**predict(models,obs,z))
    mined = mine(doc,z,y[end:])
    scores = []
    for i,*_ in obs:
        d = doc[mined[i]].astype("d")
        d -= d.mean(0)
        t = d@y[end+i]
        if min(np.linalg.norm(t),np.linalg.norm(d@z[i])) < 1.e-8:
            continue
        scores.append([normalized(t) @ normalized(d@v[i]) for v in predicted.values()])
    meta.update(eligible_check=len(scores), anchor_corr=dict(zip(predicted,np.mean(scores,0).tolist())))
    print("diagnostic",meta["anchor_corr"],time.monotonic()-start)
    del d, docs, doc, mined, rows, y, obs, predicted

    def encode(texts, z):
        out = {name:z.copy() for name in models}
        for i in range(0,len(z),512):
            seq = [e.ids for e in p.tok.encode_batch_fast(texts[i:i+512])]
            block = predict(models,list(p.batch(seq)),z[i:i+512])
            for name,v in block.items():
                out[name][i:i+len(v)] = v
        return out

    evaluate("target_new", encode, meta, [("margin","vector"), ("scaled","vector"),
             ("scaled","margin")], extra=True)
    print("elapsed",time.monotonic()-start)


if __name__ == "__main__":
    main()
