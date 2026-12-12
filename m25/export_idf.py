"""Embed a training-only K2 table into Nano for stock FastEmbed. Diagnostic only."""
import math
import shutil
import sys
import time
import numpy as np
import onnx
from onnx import helper,numpy_helper
from nano import ROOT,BASE,model,session,read,save,sha,digest,norm,package
import screen
from development import TASKS,data,score
from tokenizers import Tokenizer


def build(path,table,source=BASE):
    baseline=read("m25/baseline.json")
    assert package()==baseline["files"]
    assert table.shape==(30522,) and table.dtype==np.float32 and np.all(np.isfinite(table)&(table>0))
    assert table[101]==table[102]==1.
    g=onnx.load(source/"model.onnx")
    graph=g.graph
    assert len(graph.output)==1 and graph.node[-1].output[0]==graph.output[0].name=="token_embeddings"
    assert graph.node[-1].op_type=="Add" and g.opset_import[0].version==17
    graph.node[-1].output[0]="unscaled_states"
    graph.initializer.append(numpy_helper.from_array(table[:,None],name="query_specificity"))
    graph.node.extend([helper.make_node("Gather",["query_specificity","input_ids"],["scale"],axis=0,name="QueryWeights"),
                       helper.make_node("Mul",["unscaled_states","scale"],["token_embeddings"],name="WeightTokens")])
    onnx.checker.check_model(g,full_check=True)
    total=sum(math.prod(t.dims) for t in graph.initializer)
    assert total==baseline["graph_initializers"]+30522
    path.mkdir()
    onnx.save(g,path/"model.onnx")
    for k in baseline["files"]:
        if k!="model.onnx":
            shutil.copyfile(BASE/k,path/k)
    return dict(graph_parameters=total,conservative=34540672+30522,files={k:sha(path/k) for k in baseline["files"]},
                bytes=sum((path/k).stat().st_size for k in baseline["files"]))


def verify(path,table,smoke=False,source=BASE,tag="idf",arm="K2"):
    m=model(path)
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=512)
    ref=session(source)
    def expected(texts):
        rows=[x.ids for x in tok.encode_batch(texts)]
        width=max(map(len,rows))
        mask=np.arange(width)[None,:]<np.array(list(map(len,rows)))[:,None]
        ids=np.zeros(mask.shape,dtype=np.int64)
        ids[mask]=np.concatenate(rows)
        h=ref.run(None,dict(input_ids=ids,attention_mask=mask.astype(np.int64)))[0]
        return norm(np.stack([np.average(x[w].astype(float),axis=0,weights=table[i[w]].astype(float))
                              for i,w,x in zip(ids,mask,h,strict=True)]))
    def check(texts,b):
        x=np.stack(list(m.query_embed(texts,batch_size=b)))
        y=np.vstack([expected(texts[i:i+32]) for i in range(0,len(texts),32)])
        assert x.dtype==np.float32 and x.shape==(len(texts),1024)
        error=float(np.abs(x-y).max())
        cosine=float((norm(x.astype(float))*y).sum(1).min())
        unit=float(abs(np.linalg.norm(x,axis=1)-1).max())
        assert error<=1e-5 and cosine>=.9999 and unit<=1e-5
        return x,dict(error=error,cosine=cosine,unit=unit)
    strings=["","  ","a","café","iphone-11","😸","multiple words for padding"]+["word "*(k-2) for k in (511,512,513,600)]
    assert [len(tok.encode(t).ids) for t in strings[-4:]]==[511,512,512,512]
    out=dict(batch={})
    for b in (1,3,len(strings)):
        _,out["batch"][b]=check(strings,b)
        print(b,out["batch"][b],flush=True)
    if not smoke:
        for task in TASKS:
            docs,texts,gold,meta=data(task)
            assert meta==read(ROOT/f"{task}0.json")["inputs"]
            q,out[task]=check(texts,32)
            y,observed=score(q,docs,gold)
            report=read(f"m25/{tag}.json")
            pilot=report["tasks"][task]["variants"][arm]["25"]
            delta=ROOT/f"{tag}_delta.npz"
            assert sha(delta)==report["paired"] and sha(ROOT/f"{task}0.npz")==read(ROOT/f"{task}0.json")["raw"]
            with np.load(delta) as z,np.load(ROOT/f"{task}0.npz") as base:
                diff=y-base["y"]-z[f"{task}_{arm}_25"]
                out[task]["utility_changes"]=int((abs(diff)>1e-12).sum())
                assert np.allclose(diff,0,atol=1e-12,rtol=0), (np.max(abs(diff)),out[task])
            out[task].update(observed=observed,pilot=pilot,same_top10=observed["ranking"]==pilot["ranking"])
            print(task,out[task],flush=True)
    return out


if __name__=="__main__":
    start=time.monotonic()
    f=ROOT/"r2"/"idf-25.npy"
    assert sha(f)==read("m25/idf.json")["inputs"]["seeds"]["25"]["table"]
    table=np.load(f)
    smoke=sys.argv[1]=="smoke"
    path=ROOT/("K2-smoke" if smoke else "K2")
    rec=build(path,table)
    rec.update(source=sha(__file__),table=sha(f),checks=verify(path,table,smoke))
    assert time.monotonic()-start<600
    save(ROOT/"r2"/("idf-smoke.json" if smoke else "idf_export.json"),rec)
