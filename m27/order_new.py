"""Exploratory finite-state argument binding with centered role sums."""
import hashlib
import time
import numpy as np

from dev import evaluate, Pieces, normalized, sha
from natural_fit import load
from public_encoder import matrix
from public_words import N

CUES = ("is was are were do does did be has have had can should will would could ? , . ; :",
        "from by through via using", "to into for towards", "of about on regarding",
        "with and or plus", "not no without except vs versus than instead",
        "at in during before after between under over")
K = 1 + len(CUES)
D = 96


def bindings(row, cue, cont, codes):
    groups, roles, state = [], [], 0
    for key in row[1:-1]:
        if cue[key]:
            state = cue[key]
        elif cont[key] and groups and roles[-1] == state:
            groups[-1].append(key)
        else:
            groups.append([key])
            roles.append(state)
    zero = np.zeros((K,D), "f")
    pooled = codes[row[1:-1]].sum(0)
    if len(set(roles)) < 2:
        return pooled, zero, zero
    x = np.stack([codes[g].sum(0) for g in groups])
    x -= x.mean(0)
    back = zero.copy()
    np.add.at(zero, roles, x)
    np.add.at(back, roles, x[::-1])
    return pooled, zero, back


def features(rows, cue, cont, codes):
    p,b,r = map(np.stack, zip(*(bindings(s,cue,cont,codes) for s in rows)))
    np.testing.assert_allclose(b.sum(1), 0, atol=2e-4)
    return tuple(normalized(x.reshape(len(rows),-1)) for x in (p,b,r))


def fit(x, y):
    g = x.T @ x
    g.flat[::len(g)+1] += np.trace(g)/len(g)
    h = x.T @ y
    coef = np.linalg.solve(g, h)
    assert np.linalg.norm(g@coef-h) < 1e-4*np.linalg.norm(h)
    return coef


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def main():
    started = time.monotonic()
    p = Pieces()
    cue = np.zeros(N,"i4")
    for i, group in enumerate(CUES, 1):
        for word in group.split():
            key = p.tok.token_to_id(word)
            if key is not None:
                cue[key] = i
    cont = p.category == 1
    isolated = digest(p.t)
    p.t -= p.t.mean(0)
    _, v = np.linalg.eigh(p.t.T@p.t)
    codes = normalized(p.t@v[:,-D:])
    del p.t
    args = cue,cont,codes
    def example(s):
        return bindings(p.tok.encode(s).ids, *args)
    a,b,c = example("from london to paris")
    x,y,_ = example("from paris to london")
    np.testing.assert_allclose(a,x,atol=1e-6)
    np.testing.assert_allclose(b,-y,atol=1e-6)
    np.testing.assert_allclose(c,y,atol=1e-6)
    assert np.linalg.norm(b)>0 and not np.any(example("london paris")[1])
    raw, teacher, source = load()
    rows,target = raw[::4],teacher[::4].copy()
    del raw,teacher
    target -= normalized(matrix(rows,N)@p.w)
    for n in (128,1024,len(rows)):
        a,b,r = features(rows[:n],*args)
        g = fit(a,target[:n])
        h = fit(b,target[:n]-a@g)
        print("fit",n,time.monotonic()-started)
    meta = dict(script=sha(__file__), data=source["job"]["data"], n=len(rows),
                target=digest(target), isolated=isolated, width=D,
                arrays=[digest(x) for x in (cue,cont,codes,g,h)],
                table_bytes=sum(x.nbytes for x in (cue,cont,codes,g,h)),
                train_seconds=time.monotonic()-started, coverage=[])
    del target,a,b,r,rows
    def encode(texts,z):
        seq = [e.ids for e in p.tok.encode_batch_fast(texts)]
        a,b,r = features(seq,*args)
        u,w = a@g,b@h
        meta["coverage"].append(dict(bound=int(np.any(b,1).sum()), total=len(seq),
                                     rms=float(np.sqrt((w*w).sum(1).mean()))))
        return dict(shared=normalized(z+u), binding=normalized(z+w),
                    joint=normalized(z+u+w), reversed=normalized(z+u+r@h))
    evaluate("order_new",encode,meta,[("joint","shared"),("joint","reversed")],extra=True)


if __name__ == "__main__":
    main()
