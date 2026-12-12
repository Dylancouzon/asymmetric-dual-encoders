"""Exploratory teacher-assisted diagnostic. Read local M15.1 caches only. No training. Run at repository root."""
import os, sys, json, hashlib, time, subprocess
from pathlib import Path
os.environ.update(HF_DATASETS_OFFLINE="1",HF_HUB_OFFLINE="1",M7_DEVICE="cpu",M7_ENCODER="stella-400M-v5")
sys.path[:0]=["m15src","m7src","m11/release"]
import numpy as np
from scipy.optimize import nnls
from common import load_public, sha_file, refuse_reserved
from zero_encoder import ZeroQueryEncoder
from evalkit import score
import torch
torch.set_num_threads(4)
cache={"scifact":("e2db70d9814a","4c2362829d4c"),"nfcorpus":("ffe900f9891e","6d2862ddd521"),"scidocs":("bd21a5090644","bfd278adbb21"),"arguana":("9c80ca090028","a0d5998685e7")}
baseline=Path("results/m15_1_released_zero.json")
ref=json.loads(baseline.read_text())
snap=Path.home()/".cache/huggingface/hub/models--DylanCouzon--zero-query-encoder-v1/snapshots"/ref['snapshot']
assert sha_file(snap/"model.npz")=="a7007b1a6af120b976f093fd69ddcb5001996ec0b84b5864b4fd25d7af878abf"
assert sha_file(snap/"tokenizer.json")=="997eaeff157a7d4db899b8f2278ad3db6e323e609ae956b9c5035550f581eeee"
enc=ZeroQueryEncoder(snap,"int8")
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-12)
out={"status":"exploratory teacher-assisted diagnostic, unavailable in serving", "script_sha":sha_file(__file__),"git":subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),"baseline_sha":sha_file(baseline),"cache":{}, "sets":{}}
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
def probe(ids,t):
    idx,c=np.unique(ids,return_counts=True)
    a=enc.rows[idx].astype('d')*np.sqrt(c[:,None])
    z=a.sum(0)
    mask=(idx!=101)&(idx!=102)
    assert mask.any() and (~mask).sum()==2
    # Best one change by cosine, holding all other contributions fixed.
    opts=np.vstack([z,z-a[mask]*.5,z+a[mask]])
    best=unit(opts)[np.argmax(unit(opts)@t)]
    # Greedy pass in token-ID order. Keep, halve, or double each ordinary token type.
    b=z.copy()
    for r in a[mask]:
        opts=np.stack([b,b-r*.5,b+r])
        b=opts[np.argmax(unit(opts)@t)]
    def fit(M):
        weights,_=nnls(M.T,t)
        v=weights@M
        return unit(v) if np.linalg.norm(v)>1e-10 else unit(z)
    v=fit(a)
    s=fit(np.vstack([a[mask].sum(0),a[~mask]]))
    assert v@t+1.e-6>=max(s@t,unit(z)@t,unit(b)@t,best@t)
    return np.stack([unit(z),s,best,unit(b),v])
names=['zero','specials_only','one_change','one_pass','continuous']
rng=np.random.default_rng(20261211)
boot=[]
for d,(qkey,dkey) in cache.items():
    refuse_reserved(d)
    ts=time.time()
    data=load_public(d)
    qids=data['q_ids']
    q=cached(d,'q',qkey,data['q_texts'])
    docs=cached(d,'docs',dkey,data['doc_texts'])
    ids=[e.ids for e in enc.tokenizer.encode_batch(data['q_texts'])]
    x=np.array([probe(i,t) for i,t in zip(ids,q)],dtype='f').transpose(1,0,2)
    assert np.max(abs(x[0,:10]-enc.encode(data['q_texts'][:10])))<1.e-5
    # The first 16 stored Zero scores provide an order and metric check.
    def get(v):
        r=score(v,qids[:len(v)],docs,data["doc_ids"],data["qrels"],k=100)
        return np.array([r.get(i,0.) for i in qids[:len(v)]])
    z=np.array(ref['sets'][d]['per_query']['zero'])
    assert np.allclose(get(x[0,:16]),z[:16],atol=1.e-6)
    metric=np.stack([z]+[get(v) for v in x[1:]])
    assert np.isfinite(metric).all()
    bs=np.zeros((len(names),5000))
    for j in range(0,5000,250):
        bs[:,j:j+250]=(metric-z)[:,rng.integers(0,len(z),(250,len(z)))].mean(2)
    boot.append(bs)
    row={"n":len(z),"mean_cosine":dict(zip(names,((x*q).sum(2)).mean(1).tolist())),"ndcg":dict(zip(names,metric.mean(1).tolist())),"teacher":ref['sets'][d]['ndcg10']['teacher']}
    out['sets'][d]=row
    print(d,row,round(time.time()-ts,2),flush=True)
out['mean']={k:np.mean([r['ndcg'][k] for r in out['sets'].values()]) for k in names}
out['delta_CI95_vs_zero']={k:np.quantile(v,[.025,.975]).tolist() for k,v in zip(names,np.mean(boot,axis=0))}
print(out['mean'],out['delta_CI95_vs_zero'])
Path(__file__).with_name('weight_probe.json').write_text(json.dumps(out,indent=2)+'\n')
