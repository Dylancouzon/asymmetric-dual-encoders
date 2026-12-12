"""Compile portable Zero models using teacher vocabulary probes and v1 only."""
import json
import shutil
import numpy as np
from safetensors.numpy import load_file, save_file

from prepare import ROOT, HUB, get_vectors, sha

BASE = HUB / "models--DylanCouzon--zero-query-encoder-v1/snapshots/d06c1cc2b0cbf77be922459bfffe063873e69a3b"
MODEL = "fa798c355d9bc602f8314d7ca411c27467787cee19ad15e25390c2f9aaec37d0"
TOK = "997eaeff157a7d4db899b8f2278ad3db6e323e609ae956b9c5035550f581eeee"
LEX = slice(999,None)


def base():
    if sha(BASE/"model.safetensors") != MODEL or sha(BASE/"tokenizer.json") != TOK:
        raise ValueError("v1 mismatch")
    t = load_file(BASE/"model.safetensors")
    return t["embeddings"] * t["weights"][:,None]


def publish_local(out, name, rows):
    if rows.shape != (30522,1024) or not np.isfinite(rows).all():
        raise ValueError("invalid rows")
    path = out / name
    path.mkdir(exist_ok=False)
    scales = (np.maximum(np.abs(rows).max(axis=1),1e-12)/127).astype("f")
    codes = np.rint(rows/scales[:,None]).clip(-127,127).astype("i1")
    save_file({"embeddings":codes,"weights":scales},str(path/"model.safetensors"))
    shutil.copyfile(BASE/"tokenizer.json",path/"tokenizer.json")
    return sha(path/"model.safetensors")


def variants(w, inputs):
    x = w[LEX]
    norm = np.linalg.norm(x,axis=1,keepdims=True)
    for power in (0.,.5,1.5):
        yield f"norm{power}",x*(norm/np.median(norm))**(power-1)
    xc = x-x.mean(0)
    u = np.linalg.eigh(xc.T @ xc)[1][:,-8:]
    yield "pc8", x-.5*((xc@u)@u.T)
    for key in ("lex_doc","lex_query"):
        v,inputs[key] = get_vectors(key)
        y = v[LEX]-v[LEX].mean(0)
        residual = norm*y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-9)
        for alpha in (.15,.5):
            yield f"{key}{alpha}",x+alpha*residual


def compile_models(tag, generator):
    out = ROOT / tag
    out.mkdir(exist_ok=False)
    w = base()
    inputs = dict(tokenizer=TOK,base=MODEL,script=sha(__file__))
    files = {"v1":MODEL}
    for name,lexical in generator(w, inputs):
        candidate = w.copy()
        candidate[LEX] = lexical
        files[name] = publish_local(out,name,candidate)
    record = dict(inputs=inputs,models=files)
    (out/"manifest.json").write_text(json.dumps(record,indent=2))
    print(files)


if __name__ == "__main__":
    compile_models("u1",variants)
