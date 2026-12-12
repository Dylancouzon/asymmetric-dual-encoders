"""Train the R1 control from original pieces alone. Run from repo root."""
from pathlib import Path
import sys
import time

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from natural_fit import load
from public_encoder import matrix, weights, normalized
from public_words import BASE, N, OUT, read, save, sha, tokenizer
from term_features import Features, target
from term_fit import PARAMS, export, run

HOME = Path("work/m27")


class Pieces(Features):
    def __init__(self):
        self.tok = tokenizer()
        labels = [self.tok.id_to_token(i) for i in range(N)]
        self.length = np.array([len(s.removeprefix("##")) for s in labels])
        self.pieces = np.ones(N, "i4")
        self.category = np.array([0 if s.isascii() and s.isalpha() else
                                  1 if s.startswith("##") else 2 for s in labels])
        self.counts = np.zeros(N, "f")
        self.wh = {self.tok.token_to_id(s) for s in "what how why when where which who whose whom".split()}
        self.mark = self.tok.token_to_id("?")
        self.w = weights(BASE / "model.safetensors")
        path = OUT / "isolated.npy"
        if sha(path) != read(OUT / "table.json")["probe"]["out"]:
            raise ValueError("isolation")
        self.t = np.load(path, mmap_mode="r")[:N].copy()
        self.center = self.t[self.category == 0].mean(0, dtype="d").astype("f")

    def item(self, k):
        return self.w[k], self.t[k]

    def one(self, row, p):
        # Features.item is cached and calls source.item for the two raw directions.
        return Features.one(self.features, row, p)

    def setup(self):
        self.features = object.__new__(Features)
        self.features.__dict__.update(vars(self), source=self)
        return self

    def batch(self, rows, y=None):
        p = normalized(matrix(rows, N) @ self.w)
        for i, r in enumerate(rows):
            if not 1 <= len(set(r[1:-1])) <= 32:
                continue
            h, a, b = self.one(r, p[i])
            z = None if y is None else target(a, b, y[i].astype("d") - p[i], i == 0)
            yield i, h, a, b, z


def fit(half):
    start = time.monotonic()
    model = Pieces().setup()
    rows, y, source = load()
    if len(rows) != 131072:
        raise ValueError("training size")
    if half != "full":
        idx = {"even": 0, "odd": 1}[half]
        rows, y = rows[idx::2], y[idx::2]
    meta = dict(script=sha(__file__), source=source["job"]["data"],
                targets=sha("work/m24/natural/probe.json"), isolated=sha(OUT / "isolated.npy"),
                half=half, params=PARAMS, sklearn=sklearn.__version__, rows=len(rows),
                helpers={k:sha("m24/"+k+".py") for k in
                         ("term_features", "term_fit", "natural_fit", "public_encoder")})
    chunks = []
    for i in range(0, len(rows), 4096):
        block = [(h,z) for _,h,_,_,z in model.batch(rows[i:i+4096], y[i:i+4096])]
        chunks.append(tuple(map(np.vstack, zip(*block))))
        if i in (0,4096) or i % 32768 == 0:
            print("features", i+4096, time.monotonic()-start)
    x, z = map(np.vstack, zip(*chunks))
    del chunks, y
    meta["terms"] = len(x)
    data = {}
    for k in range(2):
        for n in ([512,8192,len(x)] if k == 0 else [len(x)]):
            fit = HistGradientBoostingRegressor(**PARAMS).fit(x[:n], z[:n,k])
            nodes, bias = export(fit)
            test = x[:n:max(n//4096,1)]
            np.testing.assert_allclose(run(test,nodes,bias), fit.predict(test), atol=1e-11, rtol=0)
            print("fit", k, n, time.monotonic()-start)
        data[f"nodes{k}"], data[f"bias{k}"] = nodes, bias
    path = HOME / f"pieces_{half}.npz"
    with path.open("xb") as f:
        np.savez(f, **data)
    save(path.with_suffix(".json"), dict(meta, model=sha(path), seconds=time.monotonic()-start))


if __name__ == "__main__":
    fit(sys.argv[1])
