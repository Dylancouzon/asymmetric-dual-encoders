"""U55. Control synthetic lexical updates with fresh screened query support."""
from pathlib import Path
import time
import sys
import numpy as np
from safetensors.numpy import load_file,save_file
from natural_input import inputs,sha,save,read,OUT as QUESTIONS
from forms_scores import Forms
from quad_table import inputs as updates,reliability,OUT as OLD,TABLE,quant
from public_encoder import weights
from natural_fit import representations
from public_eval import evaluate,TASKS

OUT = QUESTIONS.parent/"natural_support"
ARMS = ("even","odd","queries","both")


def exposure(f,rows,idx):
    reverse = np.full(len(f.w),-1,"i4")
    reverse[idx] = np.arange(len(idx))
    counts = np.zeros((2,len(idx)),"d")
    n = np.zeros(2,"i4")
    for i,r in enumerate(rows):
        seq = f.parse(r,[True,True,True,False])[0]
        keep = [reverse[k] for k in seq if k<len(reverse) and reverse[k]>=0]
        if not keep:
            continue
        for j in keep:
            counts[i%2,j] += 1/len(keep)
        n[i%2] += 1
    np.testing.assert_allclose(counts.sum(1),n,atol=1.e-7,rtol=0.)
    return counts,n


def train():
    start = time.monotonic()
    job,rows = inputs()
    f = Forms()
    idx,counts,a,b,prior = updates()
    _,two,rel = reliability(a,b,idx)
    previous = read(OLD/"models.json")
    if rel!=previous["reliability"] or prior["worker"]!=previous["worker"] or prior["job"]!=previous["job"]:
        raise ValueError("reliability")
    c,n = exposure(f,rows,idx)
    meta = dict(script=sha(__file__),forms=f.fit,inputs=sha(QUESTIONS/"job.json"),source=sha(OLD/"models.json"),
                helpers={k:sha("m24/"+k+".py") for k in ("quad_table","public_table","natural_fit","forms_scores")},
                used=n.tolist(),n=job["n"],files={})
    del f
    OUT.mkdir(exist_ok=False)
    base = load_file(TABLE/"plain.safetensors")
    def scale(v):
        return (v/v.mean()).astype("f")
    title = scale(counts)
    queries = scale(c.sum(0))
    for key,d in (("trim",title),("even",scale(c[0])),("odd",scale(c[1])),("queries",queries),("both",.5*(queries+title))):
        data = {k:v.copy() for k,v in base.items()}
        s = two/(1+d)
        if np.any(d<0) or not np.isclose(d.mean(),1.,atol=1.e-6):
            raise ValueError("penalty")
        for i in range(0,len(idx),4096):
            j = min(i+4096,len(idx))
            k = idx[i:j]
            parent = base["embeddings"][k]*base["weights"][k,None]
            updated = parent+(.5*(a[i:j]+b[i:j]))*s[i:j,None]
            q,w = quant(updated)
            np.testing.assert_allclose((q*w[:,None]-updated)/w[:,None],0.,atol=.501)
            data["embeddings"][k],data["weights"][k] = q,w
        if key=="trim":
            for name,v in load_file(OLD/"weighted.safetensors").items():
                np.testing.assert_array_equal(v,data[name])
        else:
            file = OUT/(key+".safetensors")
            save_file(data,str(file))
            meta["files"][key] = dict(sha=sha(file),protected=int((d>0).sum()),bytes=file.stat().st_size)
        print(key,time.monotonic()-start,flush=True)
    save(OUT/"fit.json",dict(meta,seconds=time.monotonic()-start))


def load(rec):
    f = Forms()
    meta = read(OUT/"fit.json")
    if (meta["script"]!=sha(__file__) or meta["source"]!=sha(OLD/"models.json")
        or meta["inputs"]!=sha(QUESTIONS/"job.json") or meta["forms"]!=f.fit
        or any(sha("m24/"+k+".py")!=h for k,h in meta["helpers"].items())
        or any(sha(OUT/(k+".safetensors"))!=meta["files"][k]["sha"] for k in ARMS)):
        raise ValueError("fit")
    rec.update(fit=meta,script=sha(__file__),baseline=sha("m24/u52.json"))
    orig = f.w
    def encode(task,texts,z):
        raw = [e.ids for e in f.model.tok.encode_batch_fast(texts)]
        out = {"trim":representations(f,raw)[0]}
        for k in ARMS:
            f.w = weights(OUT/(k+".safetensors"))
            out[k] = representations(f,raw)[0]
            f.w = orig
        return out
    return encode


def score():
    evaluate("u55",load,[(k,b) for k in ARMS for b in ("trim","v1")]+[("both","queries")])
    if sha("m24/u52.npz")!=read(Path("m24/u52.json"))["paired"]:
        raise ValueError("baseline")
    with np.load("m24/u52.npz") as a,np.load("m24/u55.npz") as b:
        for task in TASKS:
            np.testing.assert_array_equal(a[task+"_trim"],b[task+"_trim"])


if __name__=="__main__":
    {"train":train,"score":score}[sys.argv[1]]()
