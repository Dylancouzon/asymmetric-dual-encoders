"""D20. Recreate public-input vocabulary and screened question inventory in scratch."""
import hashlib
from pathlib import Path
import tempfile
import time
import numpy as np
from safetensors.numpy import load_file
import public_words as words
import natural_input as natural
import forms
from public_words import read,save,sha,BASE,MODELS
from term_native import TermZero,OUT
from unittest.mock import patch


def release():
    r = read(Path("m24/constella.json"))
    if r["repository"]!="Qdrant/constella-zero" or r["revision"]!=words.V1:
        raise ValueError("release")
    words.tokenizer()
    path = BASE/"model.npz"
    raw = (BASE/"tokenizer.json").read_bytes()
    if (r["hub_files"]["model.npz"]!=sha(path) or r["local_tokenizer_sha256"]!=MODELS["tokenizer.json"]
        or r["hub_files"]["model.safetensors"]!=MODELS["model.safetensors"]
        or r["hub_files"]["tokenizer.json"]!=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()):
        raise ValueError("release files")
    fe = load_file(BASE/"model.safetensors")
    with np.load(path) as f:
        for name,other in (("embeddings","rows_int8"),("weights","int8_scale")):
            v,x = fe[name],f[other]
            if v.shape!=x.shape or v.dtype!=x.dtype:
                raise ValueError("shape")
            np.testing.assert_array_equal(v.view("u1"),x.view("u1"))
    return r


def matched(p,q):
    a,b = read(p),read(q)
    a.pop("seconds",None)
    b.pop("seconds",None)
    if a!=b:
        raise ValueError(("metadata",p.name))
    return a


def run(dest):
    start = time.monotonic()
    receipt = Path("m24/u57.json")
    if sha(receipt)!="0d8b1f7acf732d6c79c30c0db51fde720dae232654ee9959c75e564427ee7703":
        raise ValueError("U57")
    ref = read(receipt)["build"]
    if (ref!=read(OUT/"build.json") or ref["u56"]!=sha("m24/u56.json") or ref["u49"]!=sha("m24/u49.json")
        or any(sha("m24/"+k)!=h for k,h in ref["scripts"].items())):
        raise ValueError("parent")
    meta = dict(reference=sha(receipt),script=sha(__file__),v1=release())
    prior = words.OUT
    with patch.object(words,"OUT",dest/"lexical"):
        words.prepare()
        m = matched(words.OUT/"input.json",prior/"input.json")
        _,_,ptr,ids = words.inventory()
        meta.update(titles=m["titles"],export=m["dump"],u42=m["lexicon"])
        with patch.object(forms,"OUT",dest/"extra"):
            forms.prepare()
            m = matched(forms.OUT/"job.json",prior.parent/"forms/job.json")
            _,p,x,c = forms.inputs()
            n = int((c<3).sum())
            meta.update(u48=m["data"],included=n,excluded=int(len(c)-n))
            # Concatenate in the original packing order and compare every native piece chain.
            p = np.r_[ptr,p[1:n+1]+len(ids)]
            x = np.r_[ids,x[:p[-1]-len(ids)]]
    native = TermZero("terms2")
    np.testing.assert_array_equal(native.arrays["ptr"],p)
    np.testing.assert_array_equal(native.arrays["piece"],x)
    print("matched lexical inventory",len(p)-1,time.monotonic()-start,flush=True)
    original = natural.OUT
    with patch.object(natural,"OUT",dest/"questions"):
        natural.prepare()
        m = matched(natural.OUT/"job.json",original/"job.json")
        job,rows = natural.inputs()
    if job["data"]!=sha(original/"questions.npz") or read(Path("m24/u56.json"))["training"]["job"]!=read(original/"job.json"):
        raise ValueError("questions")
    orig,seq = natural.inputs()
    if seq!=rows or orig["v1"]!=MODELS:
        raise ValueError("tokens")
    meta.update(questions=m["data"],counts=m["counts"],n=len(rows),seconds=time.monotonic()-start)
    if meta["seconds"]>720:
        raise RuntimeError("cap")
    save(Path("m24/d20.json"),meta)
    print("matched questions",len(rows),meta["seconds"],flush=True)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as p:
        run(Path(p))
