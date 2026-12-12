"""U49. Compile the public reference and compare int4 with two-bit piece residuals."""
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from public_words import N,M,BASE,OUT as TABLE,inventory,tokenizer,sha,read,save
from public_table import design
from native_public import OUT,CPP,LIB
from quad import OUT as PARENT


def pack(rows,raw,bits):
    projection = np.empty(0,"f")
    if bits==2:
        projection = (rows*raw).sum(1)/np.maximum((raw*raw).sum(1),1.e-9)
        rows = rows-projection[:,None]*raw
    y = rows.reshape(-1,16,64)
    if bits==4:
        step = np.maximum(np.abs(y).max(2),1.e-9)/7
        code = (np.rint(y/step[:,:,None]).clip(-7,7)+7).astype("u1")
        q = (code[:,:,::2]|(code[:,:,1::2]<<4)).reshape(-1,512)
    else:
        step = .5*np.sqrt((y*y).mean(2))
        for _ in range(3):
            v = np.where(y<0,-1.,1.).astype("f")*np.where(np.abs(y)>2*step[:,:,None],3.,1.).astype("f")
            step = (v*y).sum(2)/(v*v).sum(2)
        code = ((v+3)/2).astype("u1")
        q = (code[:,:,::4]|(code[:,:,1::4]<<2)|(code[:,:,2::4]<<4)|(code[:,:,3::4]<<6)).reshape(-1,256)
    return q,step,projection


def fixture():
    rng = np.random.default_rng(20261229)
    for n in (8,512):
        raw = rng.normal(size=(n,1024)).astype("f")
        rows = .8*raw+.1*rng.normal(size=raw.shape).astype("f")
        raw[0] = 0
        rows[1] = 0
        for bits in (2,4):
            codes,scale,alpha = pack(rows,raw,bits)
            values = np.unpackbits(codes,axis=1,bitorder="little").reshape(n,1024,bits)@(2**np.arange(bits))
            z = (values-7 if bits==4 else 2*values-3)*np.repeat(scale,64,axis=1)
            if bits==2:
                z += raw*alpha[:,None]
                np.testing.assert_allclose(alpha[2:],np.einsum("ij,ij->i",rows[2:],raw[2:])/
                    np.einsum("ij,ij->i",raw[2:],raw[2:]),atol=2.e-6)
            if not np.isfinite(z).all() or np.linalg.norm(z-rows)>.2*np.linalg.norm(rows):
                raise ValueError("packing")
        print("packing checked",n,flush=True)


def index(ptr,ids):
    h = np.zeros(len(ptr)-1,"i4")
    for j in range(np.diff(ptr).max()):
        k = np.flatnonzero(np.diff(ptr)>j)
        h[k] = (h[k]*131+ids[ptr[k]+j])&65535
    entry = np.argsort(h,kind="stable").astype("i4")
    bucket = np.cumsum(np.r_[0,np.bincount(h,minlength=65536)],dtype="i4")
    return bucket,entry


def build():
    fixture()
    start = time.monotonic()
    tok = tokenizer()
    _,_,ptr,ids = inventory()
    parent = read(PARENT/"models.json")
    u48 = read(Path("m24/u48.json"))
    if (parent["job"]["table"]!=sha(TABLE/"table.json") or parent["files"]["weighted"]["sha"]!=sha(PARENT/"weighted.safetensors")
        or read(TABLE/"table.json")["fallback"]!=sha(TABLE/"fallback.npz") or u48["paired"]!=sha("m24/u48.npz")
        or u48["u43"]!=sha("m24/u43.json") or read(Path("m24/u43.json"))["build"]!=sha(PARENT/"models.json")):
        raise ValueError("parent")
    include = u48["changes"]["combined minus weighted"][0]>=.001
    OUT.mkdir(exist_ok=False)
    args = ["clang++","-O3","-std=c++17","-Wall","-Wextra","-Werror","-ffp-contract=off","-dynamiclib"]
    subprocess.run(args+[str(CPP),"-o",str(LIB)],check=True)
    shutil.copyfile(BASE/"tokenizer.json",OUT/"tokenizer.json")
    rec = dict(script=sha(__file__),loader=sha("m24/native_public.py"),cpp=sha(CPP),library=sha(LIB),
               tokenizer=sha(OUT/"tokenizer.json"),helpers={k:sha("m24/"+k+".py") for k in ("public_words","public_table")},
               u43=sha("m24/u43.json"),u48=sha("m24/u48.json"),include=include,numpy=np.__version__,
               flags=args,compiler=subprocess.check_output(["clang++","--version"],text=True).splitlines()[0],models={})
    flags = np.zeros(N,"u2")
    for k in range(N):
        label = tok.id_to_token(k)
        s = label.removeprefix("##")
        flags[k] = 256*label.startswith("##")+(len(s) if s.isascii() and s.isalpha() else 0)
    with np.load(TABLE/"fallback.npz") as f:
        q,s = f["q"],f["s"]
    keep = np.flatnonzero((q!=0).any(1))
    mapping = np.full(2*N,-1,"i4")
    mapping[keep] = np.arange(len(keep))
    base = load_file(BASE/"model.safetensors")
    w = base["embeddings"]*base["weights"][:,None]
    model = load_file(PARENT/"weighted.safetensors")
    shared = dict(table=model["embeddings"][:N],weight=model["weights"][:N],original=base["embeddings"],
                  ow=base["weights"],flags=flags,codes=q[keep],step=s[keep],mapping=mapping)
    del q,s
    sources = [("core",model,N)]
    if include:
        from forms import inputs,OUT as FORMS
        job,ep,ei,_ = inputs()
        if u48["fit"]["job"]!=job or u48["fit"]["model"]!=sha(FORMS/"extra.safetensors"):
            raise ValueError("extension")
        sources.append(("broad",load_file(FORMS/"extra.safetensors"),0))
    for bits in (4,2):
        allptr,piece = ptr,ids
        arrays = [[],[],[]]
        for label,data,skip in sources:
            if label=="broad":
                allptr,piece = np.r_[ptr,len(ids)+ep[1:]].astype("i4"),np.r_[ids,ei]
                link = design(ep,ei,N)[0]
            else:
                link = design(ptr,ids,N)[0]
            for i in range(0,len(link.indptr)-1,4096):
                sel = slice(i+skip,i+skip+4096)
                target = data["embeddings"][sel]*data["weights"][sel,None]
                raw = link[i:i+4096]@w
                for blocks,block in zip(arrays,pack(target,raw,bits),strict=True):
                    blocks.append(block)
                if i in (0,4096) or i%131072==0:
                    print(label,bits,i+len(target),time.monotonic()-start,flush=True)
            bucket,entry = index(allptr,piece)
            name = label+str(bits)
            path = OUT/(name+".npz")
            with path.open("xb") as f:
                np.savez(f,**shared,ptr=allptr,piece=piece,bucket=bucket,entry=entry,
                         extra=np.vstack(arrays[0]),scale=np.vstack(arrays[1]),projection=np.concatenate(arrays[2]))
            rec["models"][name] = dict(n=len(entry),bits=bits,sha=sha(path),bytes=path.stat().st_size+
                 (OUT/"tokenizer.json").stat().st_size+LIB.stat().st_size)
            print(name,rec["models"][name]["bytes"],time.monotonic()-start,flush=True)
    rec["seconds"] = time.monotonic()-start
    save(OUT/"build.json",rec)


if __name__=="__main__":
    {"check":fixture,"build":build}[sys.argv[1]]()
