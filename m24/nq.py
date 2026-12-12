"""Scale check of the same folded lookup with a bounded-memory posting accumulator."""
import json, time, sys, tempfile, resource
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from fold import fold, calibrate, SEED
import shared as s
from common import m20_rows
from evalkit import per_query_ndcg, run_from_arrays
import pyarrow as pa
import torch

ROOT=Path('work/m15/hub_vectors')
REV='b7253e6c379163d024ddb1d6948152a91a2e3b46'
N=2681468
B=16384
DEST=Path('m24/nq.json')

def blocks(ids):
    folder=Path.home()/'.cache/huggingface/datasets/BeIR___nq/corpus/0.0.0'/REV
    off=0
    texts=[]
    for n in range(3):
        p=folder/f'nq-corpus-{n:05d}-of-00003.arrow'
        with pa.memory_map(str(p),'r') as f:
            for part in pa.ipc.open_stream(f):
                for name,t,x in zip(*(part.column(k).to_pylist() for k in ['_id','title','text'])):
                    assert ids[off]==str(name)
                    off+=1
                    texts.append(((t or '').strip()+' '+(x or '').strip()).strip())
                    if len(texts)==B:
                        yield texts
                        texts=[]
    if texts: yield texts
    assert off==N

def tf_block(texts):
    offsets, terms = [0],[]
    for i in range(0,len(texts),1024):
        for enc in s.enc.tokenizer.encode_batch(texts[i:i+1024]):
            terms.extend(enc.ids[1:-1])
            offsets.append(len(terms))
    tf=csr_matrix((np.ones(len(terms),dtype=np.float32),terms,offsets),shape=(len(texts),len(s.enc.rows)))
    tf.sum_duplicates()
    return tf

def build(ids,vecs,tmp):
    ts=time.perf_counter()
    cnt=0
    mass=0
    df=np.zeros(len(s.enc.rows),dtype=np.int64)
    sm=np.zeros(1024,dtype='d')
    files=[]
    for i,texts in enumerate(blocks(ids)):
        tf=tf_block(texts)
        p=tmp/f'{i}.npz'
        np.savez(p,ptr=tf.indptr,indices=tf.indices,counts=tf.data.astype(np.uint16))
        files.append(p)
        mass+=int(tf.data.sum(dtype='d'))
        df+=np.bincount(tf.indices,minlength=len(df))
        sm+=s.unit(vecs[cnt:cnt+len(texts)].astype('f')).sum(0,dtype='d')
        cnt+=len(texts)
        if i%20==0 or i==1: print('tokenized',cnt,'in',round(time.perf_counter()-ts,2),'s',flush=True)
    assert cnt==N
    rows=np.zeros_like(s.enc.rows)
    center=(sm/N).astype('f')
    avg=mass/N
    post=0
    print('aggregating',cnt,'docs',mass,'tokens',flush=True)
    for i,p in enumerate(files):
        with np.load(p) as a:
            ptr=a['ptr']
            tf=csr_matrix((a['counts'].astype('f'),a['indices'],ptr),shape=(len(ptr)-1,len(df)))
        lengths=np.asarray(tf.sum(axis=1)).ravel().astype('d')
        k=1.2*(.25+.75*lengths/avg)
        tf.data[:]=2.2*tf.data/(tf.data+np.repeat(k,np.diff(tf.indptr)))
        docs=s.unit(vecs[i*B:i*B+len(lengths)].astype('f'))
        rows+=tf.T.tocsr()@(docs-center)
        post+=tf.nnz
        if i%20==0: print('aggregated',i+1,len(files),round(time.perf_counter()-ts,2),'s',flush=True)
    idf=np.log((N+1)/(df+.5)).astype('f')
    idf[df==0]=0
    return s.unit(rows),idf,{'seconds':time.perf_counter()-ts,'postings':int(post),'tokens':mass}

def search(q,docs,ids,data):
    # Same cosine search as the small run, tiled over both axes. Keep 100 before self-hit removal.
    ts=time.perf_counter()
    q=torch.from_numpy(np.ascontiguousarray(q))
    best=torch.full((len(q),100),-float('inf'))
    idx=torch.zeros((len(q),100),dtype=torch.long)
    for i in range(0,len(ids),32768):
        d=torch.from_numpy(s.unit(docs[i:i+32768].astype('f')))
        for l in range(0,len(q),1024):
            r=slice(l,l+1024)
            v,j=torch.topk(q[r]@d.T,100,dim=1)
            values,p=torch.topk(torch.cat((best[r],v),1),100,dim=1)
            idx[r]=torch.gather(torch.cat((idx[r],i+j),1),1,p)
            best[r]=values
        if i%(32768*10)==0: print('scored',i+len(d),'docs',round(time.perf_counter()-ts,2),'s',flush=True)
    result=[]
    for a,b in zip(idx.numpy().reshape(-1,len(data['q_ids']),100),best.numpy().reshape(-1,len(data['q_ids']),100)):
        scores=per_query_ndcg(run_from_arrays(a,b,ids,data['q_ids']),data['qrels'])
        result.append(np.array([scores.get(k,0.) for k in data['q_ids']]))
    return np.stack(result)

def main():
    if DEST.exists(): raise FileExistsError(DEST)
    torch.set_num_threads(7)
    m=json.loads((ROOT/'manifest.json').read_text())
    assert m['revision']=='ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20'
    info=m['datasets']['nq']
    for f in ('doc_ids.json','doc_vecs.npy'):
        assert s.sha_file(ROOT/'nq'/f)==info[f]
    ids=json.loads((ROOT/'nq/doc_ids.json').read_text())
    vecs=np.load(ROOT/'nq/doc_vecs.npy',mmap_mode='r')
    assert len(ids)==N and vecs.shape==(N,1024)
    with tempfile.TemporaryDirectory(prefix="m24-nq-") as tmp:
        rows,idf,record=build(ids,vecs,Path(tmp))
    calibration=calibrate()
    model,meta=fold(s.enc,rows*idf[:,None],calibration)
    ctrl,control=fold(s.enc,s.unit(s.enc.rows)*idf[:,None],calibration)
    data=s.load_public('nq',with_corpus=False)
    assert data['pins']['revision']==REV and len(data['q_ids'])==3452
    q=np.vstack([e.encode(data['q_texts']) for e in [s.enc,model,ctrl]])
    v=search(q,vecs,ids,data)
    reference=m20_rows('nq','zero-dense')[0]
    ref=np.array([reference[i] for i in data['q_ids']])
    diff=float((v[0]-ref).mean())
    close=float(np.mean(abs(v[0]-ref)<1.e-6))
    print('reference',diff,close,flush=True)
    assert close>=.98 and abs(diff)<=.0005
    delta=v[1]-v[0]
    rng=np.random.default_rng(SEED)
    boot=np.hstack([delta[rng.integers(0,len(delta),(250,len(delta)))].mean(1) for _ in range(20)])
    record.update(status="exploratory NQ exact search",n=len(delta),source=info,baseline_diff=diff,
        baseline_match=close,ndcg=dict(zip(['zero','folded_int8','idf'],v.mean(1).tolist())),
        delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),folded=meta,idf=control,
        rss_raw=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,hashes={p:s.sha_file('m24/'+p+'.py') for p in ('fold','shared','nq')})
    print(record)
    DEST.write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__': main()
