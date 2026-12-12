"""Pack the shared query encoders. Retain no dedicated word vocabulary."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
from generalize import frozen
from packed import Query, ROOT, KINDS, N, layout, sha
from public_words import tokenizer, BASE, read, save


def quant(w):
    x=w.reshape(len(w),16,64)
    scale=np.maximum(abs(x).max(2),1.e-12)/7
    y=np.clip(np.rint(x/scale[:,:,None]),-7,7).astype("i1")+7
    packed=(y[:,:,:32] | (y[:,:,32:]<<4)).astype("u1").reshape(len(x),512)
    return packed,scale


def build():
    source = ROOT.parent/"codes_export.npz"
    codes = read(source.with_suffix(".json"))
    if codes["sha"]!=sha(source) or codes["receipt"]!=sha("m27/codes.json"):
        raise ValueError("code assets")
    path=ROOT.parent/"r9/full.npy"
    if read(Path("m27/r9.json"))["meta"]["fits"]["full"]["sha"]!=sha(path):
        raise ValueError("characters")
    add=ROOT.parent/"codes_add.npz"
    addmeta=read(add.with_suffix(".json"))
    if addmeta["sha"]!=sha(add) or addmeta["receipt"]!=sha("m27/codes.json"):
        raise ValueError("additive assets")
    tok=tokenizer()
    a=frozen().arrays
    q={}
    q["flags"],q["mapping"]=a["flags"],a["mapping"]
    q["codes"],q["steps"]=quant(a["codes"]*a["step"][:,None])
    q["chars"],q["char_steps"]=quant(np.load(path))
    with np.load(source) as f:
        q["index"],q["axes"]=f["index"],f["axes"]
        q["cross"],q["cross_scale"]=quant(f["beta"])
    strings=[tok.id_to_token(i).removeprefix("##") for i in range(N)]
    q["spelling"]=np.array([(len(s)+256*int(any(c.isdigit() for c in s)))
                            if s.isascii() and s.isalnum() else 0 for s in strings],"u2")
    print("cross layout",q["cross"].shape,q["axes"].shape)
    packed=quant(a["table"]*a["weight"][:,None])
    ROOT.mkdir(mode=0o700,exist_ok=False)
    shutil.copyfile(BASE/"tokenizer.json",ROOT/"tokenizer.json")
    flags=["clang++","-O3","-std=c++17","-ffp-contract=fast","-fassociative-math",
           "-fno-signed-zeros","-fno-trapping-math","-dynamiclib","m27/packed.cpp"]
    subprocess.run([*flags,"-o",str(ROOT/"encoder.dylib")],check=True)
    for kind,(width,_,_) in KINDS.items():
        if kind=="add":
            with np.load(add) as f:
                q["index"]=f["index"][:2*N]
                q["cross"],q["cross_scale"]=quant(f["beta"])
        q["table"],q["scale"]=(a["table"],a["weight"][:,None]) if width==8 else packed
        with (ROOT/(kind+".bin")).open("xb") as f:
            for key,(dtype,shape) in layout(kind).items():
                if q[key].shape!=shape or q[key].dtype!=np.dtype(dtype) or not np.isfinite(q[key]).all():
                    raise ValueError((key,q[key].shape,q[key].dtype,shape,dtype))
                q[key].tofile(f)
    files = {p.name:dict(sha=sha(p),bytes=p.stat().st_size) for p in ROOT.iterdir()}
    meta = dict(files=files,inputs=codes,additive=addmeta,compiler=flags,
                source={k:sha("m27/"+k) for k in ("build10.py","packed.cpp","packed.py","r9.json")},
                parent=sha("m24/d19.json"))
    save(ROOT/"manifest.json",meta)
    for kind in KINDS:
        print(kind,files[kind+".bin"]["bytes"],np.linalg.norm(Query(kind).encode("testing 1200 rpm")))


if __name__=="__main__":
    build()
