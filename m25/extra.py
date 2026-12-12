"""D5 relevance calibration and D6 backbone layer weighting."""
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np
import onnx
from onnx import numpy_helper

from nano import ROOT,BASE,STELLA,read,save,sha,digest,model,norm,session,raw
import screen
from development import prepare, TASKS
from eligible import verify


def overlap(tok,questions):
    def keys(text):
        words = re.findall(r"[^\W_]+",text.lower())
        return tuple(sorted(tok.encode(text).ids)),{tuple(words[i:i+4]) for i in range(len(words)-3)}
    bags,grams = set(),set()
    for t in TASKS:
        for text in prepare.dataset(t)[1]:
            bag,seq = keys(text)
            bags.add(bag)
            grams.update(seq)
    return np.array([i for i,q in enumerate(questions) if (pair:=keys(q))[0] not in bags and not pair[1]&grams])


def load(tag,encoder):
    squad = tag=="u5"
    root = Path(os.environ["M24_INPUT"])/("paragraphs" if squad else "judged")
    rec = read(f"m24/{tag}_source.json")["manifest"]["inputs"]["data"]
    assert read(root/"meta.json")==rec and sha(root/"meta.json")==read("m24/overlap.json")["sets"][tag]["input"]
    assert rec["teacher"]==STELLA and rec["teacher_code"]==sha("m7src/teacher.py")
    key = "docs" if squad else "titles"
    file = root/(key+".npy")
    assert sha(file)==rec[key]["sha"]
    d = np.load(file)
    assert d.shape==(rec["n_docs" if squad else "n_documents"],1024) and d.dtype==np.float32
    np.testing.assert_allclose(np.linalg.norm(d,axis=1),1.,atol=1e-5)
    if squad:
        assert sha(root/"pairs.json")==rec["pairs"]
        q,label = read(root/"pairs.json")
        assert len(q)==len(label) and min(label)>=0 and max(label)<len(d)
    else:
        assert sha(root/"pairs.npy")==rec["pairs"] and sha(root/"questions.json")==rec["questions"]
        q = read(root/"questions.json")
        pairs = np.load(root/"pairs.npy")
        assert pairs.shape==(rec["n_pairs"],3) and pairs.min()>=0 and pairs[:,1:].max()<len(d)
        label = [(set(),set()) for _ in q]
        for i,p,n in pairs:
            label[i][0].add(int(p))
            label[i][1].add(int(n))
        assert all(p and n and not p&n for p,n in label)
    assert len(q)==rec["n_queries"] and hashlib.sha256(b"".join(s.encode()+b"\0" for s in q)).hexdigest()==rec["queries"]["order"]
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(encoder.model.tokenizer.to_str())
    tok.no_padding()
    ids = overlap(tok,q)
    x = np.stack(list(encoder.query_embed([q[i] for i in ids],batch_size=32))).astype(float)
    if squad:
        pos = np.asarray(label)[ids]
        scores = x@d.T
        scores[np.arange(len(x)),pos]=-np.inf
        neg = scores.argmax(axis=1)
    else:
        pos,neg = [],[]
        for v,i in zip(x,ids,strict=True):
            p,n = map(sorted,label[i])
            pos.append(p[(d[p]@v).argmax()])
            neg.append(n[(d[n]@v).argmax()])
    assert len(ids)>=4096
    axis = d[pos].astype(float)-d[neg]
    length = np.linalg.norm(axis,axis=1,keepdims=True)
    margin = np.sum(axis*x,axis=1,keepdims=True)
    step = np.minimum(.15,np.maximum(0,.10-margin)/np.maximum(length,1e-12))
    y = axis/np.maximum(length,1e-12)*step
    return x,y,dict(manifest=sha(root/"meta.json"),kept=len(ids),ordered_rows=digest(ids.tolist()),
                    label_hash=digest([list(map(int,pos)),list(map(int,neg))]),active=int((step>0).sum()))


def rank192(w):
    u,s,v = np.linalg.svd(w,full_matrices=False)
    return (u[:,:192]*s[:192]),v[:192]


def fit():
    start = time.monotonic()
    rec = dict(tokenizer=verify(),source=sha(__file__),draws={})
    encoder = model()
    a,b = [load(tag,encoder) for tag in ("u5","u4")]
    rec.update(squad=a[2],esci=b[2])
    print(rec,flush=True)
    state = {}
    def solve(x,y):
        return np.linalg.solve(x.T@x+10*np.eye(1024),x.T@y)
    for seed in screen.SEEDS:
        rng = np.random.default_rng(seed)
        rows = [rng.choice(len(k[0]),4096,replace=False) for k in [a,b]]
        rec["draws"][seed]=[digest(idx.tolist()) for idx in rows]
        samples = [(k[0][idx],k[1][idx]) for k,idx in zip([a,b],rows,strict=True)]
        w = solve(*(np.vstack(t) for t in zip(*samples)))
        left,right = [solve(*sample) for sample in samples]
        shared = np.where(left*right>0,(left+right)/2,0)
        state[seed] = rank192(w),rank192(shared)
        assert time.monotonic()-start<600
    return rec,state


def export():
    verify()
    for j,layer in enumerate((12,8,4)):
        p = ROOT/f"layer{layer}"
        p.mkdir()
        for file in BASE.iterdir():
            if file.name!="model.onnx":
                shutil.copyfile(file,p/file.name)
        g = onnx.load(BASE/"model.onnx")
        concat,mul,add = g.graph.node[-3:]
        assert [concat.op_type,mul.op_type,add.op_type]==["Concat","MatMul","Add"]
        assert all(f"/layer.{i}/" in name for i,name in zip((11,7,3),concat.input,strict=True))
        target, = [v for v in g.graph.initializer if v.name==mul.input[1]]
        w = numpy_helper.to_array(target).copy()
        assert w.shape==(1152,1024)
        w[384*j:384*(j+1)] *= np.float32(1.2)
        target.CopyFrom(numpy_helper.from_array(w,target.name))
        onnx.checker.check_model(g)
        onnx.save(g,p/"model.onnx")
        assert sum(math.prod(t.dims) for t in g.graph.initializer)==read(ROOT/"baseline.json")["graph_initializers"]
        print(layer,sha(p/"model.onnx"),flush=True)


def variants(z,state,texts):
    x = z["x"].astype(float)
    for seed,(pooled,shared) in state.items():
        for name,(u,v) in [("margin",pooled),("margin_shared",shared)]:
            for alpha in [.5,1.5]:
                yield name+str(alpha),seed,norm(x+alpha*((x@u)@v))
    for layer in (12,8,4):
        p = ROOT/f"layer{layer}"
        m = model(p)
        q = np.stack(list(m.query_embed(texts,batch_size=32)))
        assert q.dtype==np.float32
        yield f"layer{layer}",0,q


if __name__=="__main__":
    import sys
    if sys.argv[1]=="export":
        export()
    else:
        inputs,state = fit()
        inputs["exports"] = {layer:sha(ROOT/f"layer{layer}/model.onnx") for layer in (12,8,4)}
        screen.evaluate("extra",inputs,state,variants)
