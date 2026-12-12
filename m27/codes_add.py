"""Replay the original fit and save only the additive arrays and unused reference axes to private scratch."""
import hashlib
from pathlib import Path
import time

import numpy as np

import codes
from dev import HOME, Pieces
from public_words import read, save, sha


def export():
    path = HOME/"codes_add.npz"
    receipt = Path("m27/codes.json")
    reference = read(receipt)["meta"]
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    models,axes,meta,_ = codes.build(Pieces())
    # Coverage is populated during ranking only.
    if meta!=dict(reference,panels=[]):
        raise ValueError("fit or provenance changed")
    index,beta = models["add"]
    arrays = dict(index=index,beta=beta,axes=axes)
    digest = {k:hashlib.sha256(v).hexdigest() for k,v in arrays.items()}
    fitted = reference["fits"]["add"]
    if digest!=dict(index=fitted["index"],beta=fitted["weights"],axes=reference["axis"]):
        raise ValueError("weights")
    with path.open("xb") as f:
        np.savez(f,**arrays)
    with np.load(path,allow_pickle=False) as f:
        for name,x in arrays.items():
            np.testing.assert_array_equal(f[name],x)
    info = dict(script=sha(__file__),source=sha("m27/codes.py"),receipt=sha(receipt),sha=sha(path),
                hashes=digest,shapes={k:list(v.shape) for k,v in arrays.items()},
                seconds=time.monotonic()-codes.START)
    save(path.with_suffix(".json"),info)
    print(info)


if __name__=="__main__":
    export()
