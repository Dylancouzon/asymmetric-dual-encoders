"""U49. Verify every native vector independently and score exact retrieval."""
from pathlib import Path
import numpy as np
from native_public import NativePublic,OUT,read,sha,N
from public_encoder import PublicZero,weights,matrix,normalized
from public_eval import evaluate,TASKS
from public_table import design
from quad import OUT as PARENT


def verify(encoder,rows,d,v,original):
    a = encoder.arrays
    bits = encoder.info["models"][encoder.name]["bits"]
    x = matrix(rows,N+len(a["entry"]))
    used = np.unique(x.indices)
    terms = used[used>=N]-N
    base = used[used<N]
    w = np.empty((len(used),1024),"f")
    w[:len(base)] = a["table"][base]*a["weight"][base,None]
    for i in range(0,len(terms),1024):
        k = terms[i:i+1024]
        packed = a["extra"][k]
        unpacked = np.unpackbits(packed,axis=1,bitorder="little").reshape(len(k),1024,bits)
        values = unpacked@(2**np.arange(bits))
        signed = values-7 if bits==4 else 2*values-3
        y = signed*np.repeat(a["scale"][k],64,axis=1)
        if bits==2:
            groups = [a["piece"][a["ptr"][j]:a["ptr"][j+1]] for j in k]
            y += (matrix(groups,N)@original)*a["projection"][k,None]
        w[len(base)+i:len(base)+i+len(k)] = y
    ref = normalized(x[:,used]@w+d)
    np.testing.assert_allclose(ref,v,atol=1.e-6,rtol=0)
    return float(np.max(np.abs(ref-v)))


def load(rec):
    info = read(OUT/"build.json")
    if (info["script"]!=sha("m24/native_build.py") or info["u43"]!=sha("m24/u43.json")
        or info["u48"]!=sha("m24/u48.json") or any(sha("m24/"+k+".py")!=v for k,v in info["helpers"].items())
        or read(PARENT/"models.json")["files"]["weighted"]["sha"]!=sha(PARENT/"weighted.safetensors")):
        raise ValueError("parents")
    model = PublicZero()
    weighted = weights(PARENT/"weighted.safetensors")
    count = len(weighted)
    extra = None
    if info["include"]:
        from forms import OUT as FORMS,inputs
        job,ptr,ids,_ = inputs()
        ref = read(Path("m24/u48.json"))
        if job!=ref["fit"]["job"] or sha(FORMS/"extra.safetensors")!=ref["fit"]["model"]:
            raise ValueError("extension")
        extra = weights(FORMS/"extra.safetensors")
        extended = {tuple(ids[a:b].tolist()):i+count for i,(a,b) in enumerate(zip(ptr,ptr[1:]))}
    rec.update(script=sha(__file__),build=info,helper=sha("m24/public_encoder.py"),validation={})
    fixtures = ["","test test","élève ???","[SEP] 2025 a7x 0000","poststructuralization poststructuralization",
                " ".join(["multiplication"]*720)," ".join(["aaa","q1","é","[CLS]"]*300)]
    def encode(task,texts,z):
        checks = rec["validation"][task] = {}
        texts = list(texts)+fixtures
        orig = [e.ids for e in model.tok.encode_batch_fast(texts)]
        out = {}
        for label in (["core","broad"] if info["include"] else ["core"]):
            if label=="broad":
                original_keys = model.keys
                model.keys = {**original_keys,**extended}
            try:
                parsed = [model.parse(row) for row in orig]
                rows = [r for r,_ in parsed]
                d = np.stack([model.adjust(h) for _,h in parsed])
            finally:
                if label=="broad":
                    model.keys = original_keys
            x = matrix(rows,count if label=="core" else count+len(extra))
            v = x[:,:count]@weighted
            if label=="broad":
                v += x[:,count:]@extra
            out["weighted" if label=="core" else "combined"] = normalized(v+d)[:len(z)]
            for bits in (2,4):
                name = label+str(bits)
                encoder = NativePublic(name)
                y = np.empty_like(v)
                for i,(s,expected) in enumerate(zip(texts,rows,strict=True)):
                    y[i],got = encoder.encode(s,inspect=True)
                    if got!=expected:
                        raise ValueError((name,i,"segmentation"))
                err = verify(encoder,rows,d,y,model.w[:N])
                checks[name] = dict(n=len(texts),fixtures=len(fixtures),max_error=err)
                out[name] = y[:len(z)]
                del encoder
        return out
    return encode


if __name__=="__main__":
    build = read(OUT/"build.json")
    arms = list(build["models"])
    comparisons = [(a,b) for a in arms for b in ("v1","combined" if a.startswith("broad") else "weighted")]
    comparisons.extend((a[:-1]+"2",a) for a in arms if a.endswith("4"))
    if build["include"]:
        comparisons.extend([("broad2","core2"),("broad4","core4")])
    evaluate("u49",load,comparisons)
    with np.load("m24/u49.npz") as new:
        for k,parent in (("weighted","u43"),("combined","u48")):
            if k=="combined" and not build["include"]:
                continue
            ref = Path("m24")/(parent+".json")
            if read(ref)["paired"]!=sha(ref.with_suffix(".npz")):
                raise ValueError(parent)
            with np.load(ref.with_suffix(".npz")) as old:
                for task in TASKS:
                    np.testing.assert_array_equal(new[task+"_"+k],old[task+"_"+k])
