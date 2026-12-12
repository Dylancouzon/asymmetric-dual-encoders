"""R11. Restore only V1 lexical rows in private, in-memory copies of R10."""
import hashlib
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from build10 import quant
from dev import evaluate, HOME
from natural_input import inputs
from packed import Model, FIELDS, N, Query, ROOT
from public_words import BASE, read, sha, tokenizer


def restore(kind, table, scale, mask):
    obj = Query(kind)
    for field, source in (("table",table),("scale",scale)):
        current = obj.arrays[field]
        if current.dtype != source.dtype or current.shape != source.shape:
            raise ValueError(field)
        replacement = current.copy()
        replacement[mask] = source[mask]
        obj.arrays[field] = replacement
    # Keep the NumPy buffers alive via the query object's arrays.
    obj.model = Model(*[obj.arrays[key].ctypes.data if key in obj.arrays else None
                        for key in FIELDS], obj.model.width)
    return obj


def main():
    tokenizer()  # Verify the tokenizer and released weights.
    old = read(Path("m27/packed.json"))
    if read(ROOT/"manifest.json") != old["meta"]["manifest"] or sha(HOME/"packed.npz") != old["private"]:
        raise ValueError("R10 inputs")
    job, rows = inputs()
    freq = np.zeros(N,"i8")
    for row in rows:
        freq[list(set(row[1:-1]))] += 1
    common = freq * 1000 >= len(rows)
    all_ids = np.ones(N,bool)
    v1 = load_file(BASE/"model.safetensors")
    t, s = v1["embeddings"], v1["weights"][:,None]
    q, scales = quant(t*s)
    models = dict(lean=Query("lean"), add=Query("add"),
                  original4=restore("lean",q,scales,all_ids),
                  common4=restore("lean",q,scales,common),
                  original8=restore("add",t,s,all_ids))
    info = dict(script=sha(__file__),parent=sha("m27/packed.json"),training=job["data"],
                mask=hashlib.sha256(common).hexdigest(),common=int(common.sum()),changed={})
    comparisons = [("original4","lean"),("common4","lean"),("original8","add")]
    for k,parent in comparisons:
        a,b = models[k].arrays,models[parent].arrays
        diff = np.any(a["table"] != b["table"],1) | np.any(a["scale"] != b["scale"],1)
        if not diff.any() or (k=="common4" and diff[~common].any()):
            raise ValueError("replacement mask")
        info["changed"][k]=int(diff.sum())
    def encode(texts,z):
        return {k:np.stack(list(m.query_embed(texts))) for k,m in models.items()}
    evaluate("restore",encode,info,comparisons,extra=True)
    rec=read(Path("m27/restore.json"))
    with np.load(HOME/"restore.npz") as out,np.load(HOME/"packed.npz") as ref:
        for task,r in rec["tasks"].items():
            for k in ("v1","lean","add"):
                if r["outputs"][k]!=old["tasks"][task]["outputs"][k]:
                    raise ValueError((task,k))
                np.testing.assert_array_equal(out[task+"_"+k],ref[task+"_"+k])
    print("All 18 control vector and relevance streams matched.")


if __name__=="__main__":
    main()
