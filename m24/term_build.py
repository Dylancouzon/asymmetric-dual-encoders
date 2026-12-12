"""U57. Build bounded CPU encoders, with fixed static features and no query cache."""
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from native_public import NativePublic,FIELDS
from native_build import pack,index,fixture
from term_features import Features
from public_encoder import normalized
from term_scores import models
from term_native import OUT,CPP,LIB,NAMES,N,M,validate
from public_words import BASE,MODELS,sha,save,read

EXTRA = 252317


def directions(source,keys):
    x = np.empty((len(keys),1024),"f")
    old = keys<source.f.n
    x[old] = source.t[keys[old]]
    dest = source.index[keys[~old]-source.f.n]
    off = old.sum()
    for part in np.unique(dest//8192):
        j = np.flatnonzero(dest//8192==part)
        x[off+j] = source.part[part][dest[j]%8192]
    return x-source.center


def unpack(q,s,alpha,raw,bits):
    x = np.empty((len(q),1024),"f")
    for h in range(8//bits):
        code = (q>>(bits*h))&((1<<bits)-1)
        x[:,h::8//bits] = code.astype("f")*(2 if bits==2 else 1)-(3 if bits==2 else 7)
    x *= np.repeat(s,64,axis=1)
    if bits==2:
        x += alpha[:,None]*raw
    return x


def raw_pieces(a,lo,hi):
    from scipy.sparse import csr_matrix
    ptr = a["ptr"][lo:hi+1]
    ids = a["piece"][ptr[0]:ptr[-1]]
    t = csr_matrix((np.ones(len(ids),"f"),ids.copy(),ptr-ptr[0]),shape=(hi-lo,N))
    t.sum_duplicates()
    t.data = np.sqrt(t.data)
    return t


def build():
    start = time.monotonic()
    fixture()
    r = read(Path("m24/u56.json"))
    check = {}
    trees = models(check)["full"]
    if (check["meta"]!=r["meta"] or check["training"]!=r["training"] or r["paired"]!=sha("m24/u56.npz")
        or r["script"]!=sha("m24/term_scores.py")):
        raise ValueError("U56")
    f = Features()
    v = f.f
    n = N+M+EXTRA
    if v.n!=N+M or not np.all(v.cat[:EXTRA]<3) or not np.all(v.cat[EXTRA:]==3):
        raise ValueError("terms")
    tags = np.zeros(n,"u1")
    tags[list(f.wh)]=1
    tags[f.mark]=2
    flat = np.stack([a for a,b in trees])
    tree = np.stack([flat[k] for k in ("key","left","right")],axis=-1)
    threshold = flat["value"].copy()
    bias = np.array([b for a,b in trees])
    OUT.mkdir(exist_ok=False)
    args = ["clang++","-O3","-std=c++17","-Wall","-Wextra","-Werror","-ffp-contract=off","-dynamiclib"]
    subprocess.run(args+[str(CPP),"-o",str(LIB)],check=True)
    shutil.copyfile(BASE/"tokenizer.json",OUT/"tokenizer.json")
    files = ("term_build.py","term_native.cpp","term_native.py","native_public.cpp","native_public.py",
             "native_build.py","term_scores.py","term_features.py","public_words.py")
    rec = dict(scripts={k:sha("m24/"+k) for k in files},u56=sha("m24/u56.json"),u49=sha("m24/u49.json"),
               library=sha(LIB),flags=args,compiler=subprocess.check_output(["clang++","--version"],text=True).splitlines()[0],
               tokenizer=sha(OUT/"tokenizer.json"),numpy=np.__version__,models={})
    if rec["tokenizer"]!=MODELS["tokenizer.json"]:
        raise ValueError("tokenizer")
    for name in NAMES:
        bits = int(name[-1])
        prior = NativePublic("broad"+str(bits))
        if prior.info!=read(Path("m24/u49.json"))["build"]:
            raise ValueError("U49")
        q = prior.arrays
        a = {k:q[k] for k in FIELDS}
        a["ptr"] = q["ptr"][:n-N+1]
        a["piece"] = q["piece"][:a["ptr"][-1]]
        a["bucket"],a["entry"] = index(a["ptr"],a["piece"])
        for k in ("extra","scale","projection"):
            a[k] = q[k][:n-N]
        for g,k in v.model.keys.items():
            j = k-N
            if tuple(a["piece"][a["ptr"][j]:a["ptr"][j+1]])!=g:
                raise ValueError("old order")
        for g,k in v.keys.items():
            j = k+M
            if k<EXTRA and tuple(a["piece"][a["ptr"][j]:a["ptr"][j+1]])!=g:
                raise ValueError("new order")
        a.update(tags=tags,features=np.empty((n,23),"f"),tree=tree,threshold=threshold,bias=bias,
            centers=np.empty((N,512),"u1"),center_scale=np.empty((N,16),"f"),
            rest=np.empty((n-N,bits*128),"u1"),residual=np.empty((n-N,16),"f"),
            alpha=np.empty(n-N if bits==2 else 0,"f"))
        orig = q["original"]*q["ow"][:,None]
        for offset,limit in ((0,N),(N,n)):
            for i in range(offset,limit,4096):
                j = min(i+4096,limit)
                keys = np.arange(i,j)
                w = np.empty((j-i,1024),"f")
                old = keys<v.n
                w[old] = v.w[keys[old]]
                w[~old] = v.extra[keys[~old]-v.n]
                x = directions(f.source,keys)
                u,b = normalized(w),normalized(x)
                static = np.column_stack([np.linalg.norm(w,axis=1),np.linalg.norm(x,axis=1),
                          (u*b).sum(1),f.length[keys],f.pieces[keys],f.category[keys],f.counts[keys],u[:,:8],b[:,:8]])
                a["features"][i:j] = static
                for k in (i,j-1):
                    _,single,s = f.item(k)
                    np.testing.assert_allclose(b[k-i],single,atol=1.e-6)
                    np.testing.assert_allclose(s,static[k-i],atol=1.e-6)
                if not offset:
                    a["centers"][i:j],a["center_scale"][i:j],_ = pack(b,None,4)
                else:
                    sel = slice(i-N,j-N)
                    if bits==2:
                        raw = raw_pieces(a,i-N,j-N)@orig
                        u = normalized(unpack(a["extra"][sel],a["scale"][sel],a["projection"][sel],raw,bits))
                    c,s,d = pack(b,u,bits)
                    a["rest"][sel],a["residual"][sel] = c,s
                    if bits==2:
                        a["alpha"][sel] = d
                if i in (0,4096,N) or j==limit or (i-offset)%131072==0:
                    print(name,j,time.monotonic()-start,flush=True)
        validate(a,bits,n-N)
        path = OUT/(name+".npz")
        with path.open("xb") as stream:
            np.savez(stream,**a)
        rec["models"][name] = dict(n=n-N,bits=bits,sha=sha(path),bytes=path.stat().st_size+
              LIB.stat().st_size+(OUT/"tokenizer.json").stat().st_size)
        print(name,rec["models"][name],flush=True)
        del a,q,prior
    save(OUT/"build.json",dict(rec,seconds=time.monotonic()-start))


if __name__=="__main__":
    build()
