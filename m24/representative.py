"""D10. Two-sided interpolation diagnostic. No training or reusable probe dictionary."""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from blocks import TASKS,tokenize
import edge_effects as d8
from prepare import dataset,get_vectors,ROOT,sha,REV
from forums import FORUMS,forum
from universal import base,MODEL
from dict_worker import teacher

OUT = ROOT/"diagnostic_only_interpolation"
ARMS = ("cross","average","coarse","unrepresented")
SEED = 20261214


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)


def centers(tok,w):
    ids = np.asarray([i for i in range(999,len(w))
                      if tok.id_to_token(i).isascii() and tok.id_to_token(i).isalpha()])
    x = unit(w[ids])
    init = np.random.default_rng(SEED).choice(len(x),128,replace=False)
    c = x[init]
    for j in range(12):
        a = (x@c.T).argmax(1)
        if len(np.unique(a))!=128:
            raise ValueError("empty")
        c = unit(np.stack([x[a==i].mean(0) for i in range(128)]))
    reps = {(int(k),) for k in ids[(c@x.T).argmax(1)]}
    if len(reps)!=128:
        raise ValueError("duplicate")
    return reps


def build(rows,w,reps):
    vocab = sorted({k for row in rows for k in row})
    r = unit(w[[k[0] for k in reps]])
    x = []
    for k in vocab:
        a,b = np.unique(k,return_counts=True)
        x.append(np.sqrt(b.astype("f"))@w[a])
    near = (unit(np.stack(x))@r.T).argmax(1)
    mapping = {k:k if k in reps else reps[j] for k,j in zip(vocab,near,strict=True)}
    parts = set(vocab)|set(reps)
    for row in rows:
        for a,b in zip(row,row[1:]):
            u,v = mapping[a],mapping[b]
            parts.update((a+v,u+b,u+v))
    return mapping,sorted(parts,key=lambda k:(len(k),k))


def interpolate(rows,mapping,lookup,values):
    out = np.zeros((4,len(rows),1024),"f")
    def effect(a,b):
        return values[lookup[a+b]]-.5*(values[lookup[a]]+values[lookup[b]])
    count = unknown = 0
    for i,row in enumerate(rows):
        for a,b in zip(row,row[1:]):
            count += 1
            u,v = mapping[a],mapping[b]
            first,second,coarse = effect(a,v),effect(u,b),effect(u,v)
            cross = first+second-coarse
            out[0,i] += cross
            out[1,i] += .5*(first+second)
            out[2,i] += coarse
            if u!=a and v!=b:
                unknown += 1
                out[3,i] += cross
            elif count%157==0:
                np.testing.assert_allclose(cross,effect(a,b),atol=1.e-6)
        out[:,i] /= 2*np.sqrt(max(1,len(row)-1))
    return out,count,unknown


def collect():
    start = time.monotonic()
    tok,w = tokenize(),base()
    cont = [tok.id_to_token(i).startswith("##") for i in range(len(w))]
    reps = sorted(centers(tok,w)|d8.frequent(tok,cont))
    print("representatives",len(reps),flush=True)
    encode,t,torch = teacher()
    if t.TEACHER_REV!=REV or t.DEVICE!="mps" or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    info = dict(script=sha(__file__),d8=sha("m24/d8.json"),model=MODEL,helper=sha("m24/dict_worker.py"),
                teacher=sha("m7src/teacher.py"),prefix=t.QUERY_PREFIX,revision=REV,torch=torch.__version__,
                reps=reps,seed=SEED,tasks={})
    OUT.mkdir(exist_ok=True)
    for task in TASKS:
        stamp = OUT/(task+".json")
        path = OUT/(task+".npy")
        texts = (forum if task in FORUMS else dataset)(task)[1]
        rows = [d8.groups(e.ids,cont) for e in tok.encode_batch_fast(texts)]
        ref,meta = get_vectors("query_"+task)
        if t.sha_texts(texts)!=meta["query_order"] or t.QUERY_PREFIX!=meta["prefix"]:
            raise ValueError("order")
        job = hashlib.sha256(json.dumps([task,meta,{k:v for k,v in info.items() if k!="tasks"}],
                                         sort_keys=True).encode()).hexdigest()
        if stamp.exists():
            rec = json.loads(stamp.read_text())
            if rec["job"]!=job or rec["sha"]!=sha(path):
                raise ValueError("resume")
            info["tasks"][task] = rec
            continue
        checks = []
        for n in (16,256):
            y = encode([sum(row,()) for row in rows[:n]])
            check = float((ref[:n]*y).sum(1).min())
            if check<.999:
                raise ValueError("check")
            checks.append(check)
            print(task,"check",n,check,time.monotonic()-start,flush=True)
        mapping,keys = build(rows,w,reps)
        lookup = {k:j for j,k in enumerate(keys)}
        values = np.empty((len(keys),1024),"f")
        for i in range(0,len(keys),4096):
            values[i:i+4096] = encode(keys[i:i+4096])
            mem = torch.mps.driver_allocated_memory()
            elapsed = time.monotonic()-start
            if mem>11*2**30 or elapsed>1200:
                raise ValueError("resource cap")
            if i in (0,4096) or i%16384==0:
                print(task,min(len(keys),i+4096),len(keys),elapsed,mem,flush=True)
        out,n,m = interpolate(rows,mapping,lookup,values)
        del lookup,values
        with path.open("xb") as f:
            np.save(f,out)
        rec = dict(job=job,sha=sha(path),n=len(keys),order=meta["query_order"],checks=checks,
                   edges=n,unrepresented=m)
        info["tasks"][task] = rec
        with stamp.open("x") as f:
            json.dump(rec,f)
        print(task,n,m,time.monotonic()-start,flush=True)
    with (OUT/"meta.json").open("x") as f:
        json.dump(info,f,indent=2)


def load(rec):
    from directions import norm
    parent = d8.load(rec)
    rec["interpolation"] = m = json.loads((OUT/"meta.json").read_text())
    if (m["script"]!=sha(__file__) or m["d8"]!=sha("m24/d8.json") or m["model"]!=MODEL
        or m["helper"]!=sha("m24/dict_worker.py") or m["teacher"]!=sha("m7src/teacher.py")
        or m["revision"]!=REV or m["prefix"]!=rec["probe"]["prompt"]):
        raise ValueError("input")
    rec["label"] = "Development interpolation diagnostic. Never use for training."
    def encode(task,texts,z):
        old = parent(task,texts,z)
        info = m["tasks"][task]
        path = OUT/(task+".npy")
        if info["sha"]!=sha(path) or info["order"]!=rec["probe"]["tasks"][task]["queries"]:
            raise ValueError("scores")
        # Parent normalization removed the length. Recover it from independent raw inputs.
        from rule_scores import models
        from rules import flatten,predict
        from omit_input import PARENT
        from screen import TextEmbedding
        fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(PARENT.resolve()),local_files_only=True)
        _,trees,_,tok = models()
        raw = np.stack(list(fe.query_embed(texts,batch_size=64)))
        raw += predict(trees["correction"],*flatten([e.ids for e in tok.encode_batch_fast(texts)]))
        np.testing.assert_array_equal(norm(raw),old["wp64_rules"])
        out = {k:old[k] for k in ("forward","wp64_rules","common")}
        for k,adj in zip(ARMS,np.load(path),strict=True):
            out[k] = norm(raw+adj)
        return out
    return encode


if __name__=="__main__":
    if sys.argv[1]=="collect":
        collect()
    elif sys.argv[1]=="score":
        from probe_scores import evaluate
        evaluate("d10",load,[(a,b) for a in ARMS for b in ("wp64_rules","v1","forward")]+
                 [("cross","average"),("cross","common")])
        with np.load("m24/d10.npz") as new,np.load("m24/d8.npz") as old:
            for task in TASKS:
                for name in ("wp64_rules","forward","common"):
                    np.testing.assert_array_equal(new[task+"_"+name],old[task+"_"+name])
