"""M24 exploratory retrieval over existing vectors. No fitted document model or retained index."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys, time, json, shutil, hashlib
import numpy as np
import shared as s
from lexical import postings
from common import m20_rows
from zero_encoder import ZeroQueryEncoder

EXTRA=("fiqa","trec-covid")
ALPHA=.25
SEED=20261211

def inputs(d):
    s.refuse_reserved(d)
    if d=="trec-covid":
        from common import _six_access_trail
        import pyarrow.parquet as pq
        _six_access_trail(d)
        row=json.loads(Path("results/m20_beir15_scores/trec-covid/zero-dense.json").read_text())
        base=Path.home()/".cache/huggingface/hub/datasets--BeIR--trec-covid/snapshots"/row["revision"]
        cp=base/"corpus/corpus-00000-of-00001.parquet"
        assert s.sha_file(cp)=="d76cea1b2304dbe67a1a54f7376a61de294976682a1d7d58d82de27141f3ba4a"
        fixture=json.loads(Path("results/frozen_eval/trec-covid.json").read_text())
        assert set(row["scores"])==set(fixture["queries"])
        data=dict(q_ids=list(fixture["queries"]),q_texts=list(fixture["queries"].values()),
                  qrels=fixture["qrels"],doc_ids=[],doc_texts=[],
                  pins={k:row[k] for k in ("source","revision","qrels_source","qrels_revision","split")})
        for batch in pq.ParquetFile(cp).iter_batches(batch_size=4096):
            for r in batch.to_pylist():
                data["doc_ids"].append(str(r["_id"]))
                data["doc_texts"].append(((r.get("title") or "").strip()+" "+(r.get("text") or "").strip()).strip())
        assert len(data["doc_ids"])==row["n_docs"]
    else:
        data=s.load_public(d)
    if d in s.cache:
        docs=s.cached(d,'docs',s.cache[d][1],data['doc_texts'])
        return data,docs
    if d=="fiqa":
        p=Path("artifacts/demo-stella/fiqa")
        pos={key:i for i,key in enumerate(json.loads((p/'doc_ids.json').read_text()))}
        paths=[p/'doc_vecs.npy']
        docs=np.load(paths[0])[[pos[k] for k in data['doc_ids']]]
    elif d=="trec-covid":
        paths=[Path(f'work/m15/vecs/trec-covid/shard_{i:05d}.npy') for i in range(9)]
        docs=np.concatenate([np.load(p) for p in paths])
    else:
        raise ValueError(d)
    s.out["cache"].update({str(p):s.sha_file(p) for p in paths})
    assert docs.shape==(len(data["doc_ids"]),1024)
    return data,s.unit(docs.astype('f'))

def aggregate(ids,rows):
    idx,c=np.unique(ids,return_counts=True)
    return (rows[idx]*np.sqrt(c,dtype='f')[:,None]).sum(0)

def make_table(rows):
    scale=np.maximum(np.abs(rows).max(1),1.e-12)/127
    codes=np.rint(rows/scale[:,None]).clip(-127,127).astype('int8')
    with TemporaryDirectory() as folder:
        for f in ('config.json','tokenizer.json'):
            shutil.copyfile(s.snap/f,Path(folder)/f)
        np.savez(Path(folder)/"model.npz",rows_int8=codes,int8_scale=scale)
        enc=ZeroQueryEncoder(folder,'int8')
    assert np.array_equal(enc.rows,codes*scale[:,None])
    return enc,codes.nbytes+scale.nbytes

def fold(enc,hints,calibration):
    ratios=[]
    for seq in calibration:
        r=np.linalg.norm(aggregate(seq,hints))
        if r>1.e-6:
            ratios.append(np.linalg.norm(aggregate(seq,enc.rows))/r)
    assert ratios
    k=float(ALPHA*np.median(ratios))
    table,size=make_table(enc.rows+k*hints)
    return table,{'n_calibration_matches':len(ratios),'k':k,'int8_and_scale_bytes':size}

def measure(d,calibration):
    enc=s.enc
    data,docs=inputs(d)
    qids=data["q_ids"]
    def metric(v):
        assert v.shape==(len(qids),1024) and np.allclose(np.linalg.norm(v,axis=1),1.,atol=1.e-5)
        r=s.score(v,qids,docs,data['doc_ids'],data['qrels'])
        return np.array([r.get(q,0.) for q in qids])
    z=enc.encode(data['q_texts'])
    values={'zero':metric(z)}
    if d in EXTRA:
        prev=m20_rows(d,'zero-dense')[0]
        ref=np.array([prev[i] for i in qids])
    else:
        ref=np.array(s.ref['sets'][d]['per_query']['zero'])
    close=float(np.mean(np.abs(ref-values['zero'])<1.e-6))
    diff=float(np.mean(values['zero']-ref))
    print('check',d,close,diff,flush=True)
    if close<.98 or abs(diff)>.0005: raise ValueError('Zero reference mismatch')
    start=time.perf_counter()
    rows,idf,tf=postings(enc,data["doc_texts"],docs)
    hints=rows*idf[:,None]
    table,record=fold(enc,hints,calibration)
    record.update(n=len(qids),docs=len(docs),postings=int(tf.nnz),build_seconds=time.perf_counter()-start,
                  baseline_match=close,baseline_diff=diff,pins=data['pins'])
    del tf
    ids=[r.ids for r in enc.tokenizer.encode_batch(data['q_texts'])]
    h=s.unit(np.stack([aggregate(i,hints) for i in ids]))
    values['two_tables']=metric(s.unit(z+ALPHA*h))
    values['folded_int8']=metric(table.encode(data['q_texts']))
    values['folded_float']=metric(s.unit(np.stack([aggregate(i,enc.rows)+record['k']*aggregate(i,hints) for i in ids])))
    mask=np.flatnonzero(idf)
    shuffled=hints.copy()
    shuffled[mask]=rows[np.random.default_rng(SEED).permutation(mask)]*idf[mask,None]
    controls={'shuffle':shuffled, 'idf':s.unit(enc.rows)*idf[:,None]}
    for label,a in controls.items():
        v,ctrl=fold(enc,a,calibration)
        record[label+'_k']=ctrl['k']
        values[label]=metric(v.encode(data['q_texts']))
    record['ndcg']={k:float(a.mean()) for k,a in values.items()}
    record['wins_ties_losses']=[int((f(values['folded_int8'],values['zero'])).sum()) for f in (np.greater,np.equal,np.less)]
    print(d,record,flush=True)
    return values,record

def summarize(records,arrays,sets):
    sets=list(sets)
    names=list(arrays[sets[0]])
    rng=np.random.default_rng(SEED)
    boot=[]
    for d in sets:
        v=np.stack(list(arrays[d].values()))
        bs=np.zeros((len(names),5000))
        for j in range(0,5000,250):
            bs[:,j:j+250]=v[:,rng.integers(0,v.shape[1],(250,v.shape[1]))].mean(2)
        boot.append(bs)
    bs=np.mean(boot,axis=0)
    return {'sets':list(sets),'mean':{k:float(np.mean([records[d]['ndcg'][k] for d in sets])) for k in names},
            'delta_CI95_vs_zero':{k:np.quantile(v-bs[0],[.025,.975]).tolist() for k,v in zip(names,bs)},
            'folded_minus_idf_CI95':np.quantile(bs[names.index('folded_int8')]-bs[names.index('idf')],[.025,.975]).tolist()}

def calibrate():
    source=Path("work/m15_1/fit_texts.json")
    assert s.sha_file(source)=="85b45c94908ae46106036d1b2bbd1b350c80ad172094c6051e6cc9c3dad29ba5"
    texts=json.loads(source.read_text())
    idx=np.random.default_rng(SEED).permutation(len(texts))[:4096]
    return [item.ids for item in s.enc.tokenizer.encode_batch([texts[i] for i in idx])]

if __name__=="__main__":
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path('m24/fold.json')
    if dest.exists(): raise FileExistsError(dest)
    ids=calibrate()
    result=dict(s.out,status="exploratory, six known-test datasets, no teacher queries or labels in lookup construction",
                script_sha=s.sha_file(__file__),postings_sha=s.sha_file('m24/lexical.py'),alpha=ALPHA)
    arrays={}
    for d in (*s.cache,*EXTRA):
        arrays[d],result["sets"][d]=measure(d,ids)
    for name,sets in [('first_four',s.cache),('extension',EXTRA),('six',arrays)]:
        result[name]=summarize(result['sets'],arrays,sets)
        print(name,result[name],flush=True)
    dest.write_text(json.dumps(result,indent=2)+'\n')
