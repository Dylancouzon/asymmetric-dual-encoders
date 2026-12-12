"""Exploratory lookup-only experiments. Read local M15.1 caches only. No training. Run at repository root."""
import os, sys, json, hashlib, time, subprocess
from pathlib import Path
os.environ.update(HF_DATASETS_OFFLINE="1",HF_HUB_OFFLINE="1",M7_DEVICE="cpu",M7_ENCODER="stella-400M-v5")
sys.path[:0]=["m15src","m7src","m11/release"]
import numpy as np

from common import load_public, sha_file, refuse_reserved
from zero_encoder import ZeroQueryEncoder
from evalkit import score
import torch
torch.set_num_threads(2)
cache={"scifact":("e2db70d9814a","4c2362829d4c"),"nfcorpus":("ffe900f9891e","6d2862ddd521"),"scidocs":("bd21a5090644","bfd278adbb21"),"arguana":("9c80ca090028","a0d5998685e7")}
baseline=Path("results/m15_1_released_zero.json")
ref=json.loads(baseline.read_text())
snap=Path.home()/".cache/huggingface/hub/models--DylanCouzon--zero-query-encoder-v1/snapshots"/ref['snapshot']
assert sha_file(snap/"model.npz")=="a7007b1a6af120b976f093fd69ddcb5001996ec0b84b5864b4fd25d7af878abf"
assert sha_file(snap/"tokenizer.json")=="997eaeff157a7d4db899b8f2278ad3db6e323e609ae956b9c5035550f581eeee"
enc=ZeroQueryEncoder(snap,"int8")
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-12)
out={"status":"exploratory, four known-test sets, exact nDCG@10", "helper_sha":sha_file(__file__),"git":subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),"baseline_sha":sha_file(baseline),"cache":{}, "sets":{}}
def cached(d,kind,key,texts):
    p=Path("work/enc")/f"e8-six-{d}-{kind}-fp16-{key}"
    meta=json.loads((p/'meta.json').read_text())
    assert meta["revision"]=="ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20"
    assert meta["model"]=="NovaSearch/stella_en_400M_v5"
    assert meta['prefix']==("Instruct: Given a web search query, retrieve relevant passages that answer the query.\nQuery: " if kind=="q" else "")
    h=hashlib.sha256()
    for t in texts: h.update(t.encode('utf-8','surrogatepass')+b'\x00')
    assert h.hexdigest()==meta["corpus_sha256"]
    rec=json.loads((p/'shards.json').read_text())['shards']['00000']
    assert not rec['trusted_on_first_use'] and sha_file(p/'shard_00000.npy')==rec['sha256']
    out['cache'][str(p)]=[h.hexdigest(),rec['sha256']]
    x=np.load(p/'shard_00000.npy').astype('f')
    assert x.shape==(len(texts),1024) and np.all(np.isfinite(x))
    return unit(x)

def training(limit=50000):
    """M15.1 stand-in list, shuffled reproducibly. Only for exploratory comparisons."""
    p=Path("work/enc/trainq-349777-fp16-3f56966d805c")
    texts=Path("work/m15_1/fit_texts.json")
    assert sha_file(texts)=="85b45c94908ae46106036d1b2bbd1b350c80ad172094c6051e6cc9c3dad29ba5"
    assert sha_file(p/"combined.f16")=="ee6cbe9b72b8751fb563d34eaab07f5c7399ea5b5a04ac92e6a7b6076ead75b0"
    t=json.loads(texts.read_text())
    meta=json.loads((p/"meta.json").read_text())
    h=hashlib.sha256()
    for s in t: h.update(s.encode("utf-8","surrogatepass")+b"\x00")
    assert h.hexdigest()==meta['corpus_sha256'] and len(t)==349777
    assert meta['revision']=='ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20'
    idx=np.random.default_rng(20261211).permutation(len(t))[:limit]
    vec=np.memmap(p/"combined.f16",mode="r",dtype="float16",shape=(len(t),1024))
    y=unit(vec[idx].astype('f'))
    ids=[]
    for i in range(0,len(idx),2048):
        ids.extend(x.ids for x in enc.tokenizer.encode_batch([t[j] for j in idx[i:i+2048]]))
    out['training']={'n':len(idx),'seed':20261211,'texts':h.hexdigest(),'cache':str(p)}
    return enc,ids,y

def evaluate(enc, arms, dest, metadata):
    names=['zero',*arms]
    assert len(set(names))==len(names)
    rng=np.random.default_rng(20261211)
    boot=[]
    results=dict(out,metadata=metadata,sets={},script_sha=sha_file(sys.argv[0]))
    for d,(qkey,dkey) in cache.items():
        refuse_reserved(d)
        data=load_public(d)
        qids=data['q_ids']
        q=cached(d,'q',qkey,data['q_texts'])
        docs=cached(d,'docs',dkey,data['doc_texts'])
        ids=[e.ids for e in enc.tokenizer.encode_batch(data['q_texts'])]
        z=np.array(ref['sets'][d]['per_query']['zero'])
        def get(v):
            r=score(v,qids[:len(v)],docs,data["doc_ids"],data["qrels"],k=100)
            return np.array([r.get(i,0.) for i in qids[:len(v)]])
        assert np.allclose(get(enc.encode(data['q_texts'][:16])),z[:16],atol=1.e-6)
        metric=[z]
        cos={}
        for name,fn in arms.items():
            v=unit(np.asarray([fn(i) for i in ids],dtype='f'))
            assert v.shape==q.shape and np.allclose(np.linalg.norm(v,axis=1),1.,atol=1.e-5)
            metric.append(get(v))
            cos[name]=float((q*v).sum(1).mean())
        metric=np.stack(metric)
        assert np.isfinite(metric).all()
        bs=np.zeros((len(names),5000))
        for j in range(0,5000,250):
            bs[:,j:j+250]=(metric-z)[:,rng.integers(0,len(z),(250,len(z)))].mean(2)
        boot.append(bs)
        results['sets'][d]={'n':len(z),'ndcg':dict(zip(names,metric.mean(1).tolist())),'cosine':cos}
        print(d,results['sets'][d]['ndcg'],flush=True)
    results['mean']={k:float(np.mean([r['ndcg'][k] for r in results['sets'].values()])) for k in names}
    results['delta_CI95_vs_zero']={k:np.quantile(v,[.025,.975]).tolist() for k,v in zip(names,np.mean(boot,axis=0))}
    print(results['mean'],results['delta_CI95_vs_zero'],flush=True)
    path=Path(dest)
    if path.exists(): raise FileExistsError(path)
    path.write_text(json.dumps(results,indent=2)+'\n')
    return results
