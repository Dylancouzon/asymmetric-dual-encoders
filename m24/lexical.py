"""Untrained collection-specific retrieval rule. Sum centered document vectors per posting list.

No training, labels, relevance feedback, new document vectors or corpus-derived export.
All posting statistics stay in RAM for one collection. Run from root with .venv/bin/python.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
import shared as s


def postings(enc, texts, docs):
    # BM25 with k1=1.2, b=0.75 on uncased WordPieces, truncation as in Zero.
    offsets, terms = [0], []
    for i in range(0,len(texts),256):
        for r in enc.tokenizer.encode_batch(texts[i:i+256]):
            terms.extend(r.ids[1:-1])
            offsets.append(len(terms))
    tf=csr_matrix((np.ones(len(terms),dtype='f'),terms,offsets),shape=(len(texts),len(enc.rows)))
    tf.sum_duplicates()
    df=np.bincount(tf.indices,minlength=tf.shape[1])
    idf=np.log((len(texts)+1)/(df+.5)).astype('f')
    lengths=np.diff(offsets)
    k=1.2*(.25+.75*lengths/lengths.mean())
    tf.data[:]=2.2*tf.data/(tf.data+np.repeat(k,np.diff(tf.indptr)))
    # Each posting contributes its document direction relative to the collection.
    rows=tf.T.tocsr()@(docs-docs.mean(0))
    rows=s.unit(rows)
    idf[df==0]=0
    return rows,idf,tf


def compare(d,enc):
    s.refuse_reserved(d)
    data=s.load_public(d)
    docs=s.cached(d,'docs',s.cache[d][1],data['doc_texts'])
    rows,idf,tf=postings(enc,data['doc_texts'],docs)
    ids=[e.ids for e in enc.tokenizer.encode_batch(data['q_texts'])]
    zero=enc.encode(data['q_texts'])
    hints=[]
    reweighted=[]
    for q,vec in zip(ids,zero):
        u,c=np.unique(q[1:-1],return_counts=True)
        w=(np.sqrt(c)*idf[u]).astype('f')
        h=w@rows[u]
        hints.append(s.unit(h) if np.linalg.norm(h)>1e-6 else vec)
        a=w@s.unit(enc.rows[u])
        reweighted.append(s.unit(a) if np.linalg.norm(a)>1e-6 else vec)
    hints=np.asarray(hints)
    runs={'zero':zero,'idf_control':s.unit(zero+.25*np.asarray(reweighted)),
          'postings_only':hints,'add_0.25':s.unit(zero+.25*hints),'add_0.5':s.unit(zero+.5*hints)}
    qids=data['q_ids']
    scores=[]
    for name,v in runs.items():
        assert np.allclose(np.linalg.norm(v,axis=1),1,atol=1.e-5)
        r=s.score(v,qids,docs,data['doc_ids'],data['qrels'])
        scores.append([r.get(i,0.) for i in qids])
    scores=np.asarray(scores)
    assert np.allclose(scores[0],s.ref['sets'][d]['per_query']['zero'],atol=1.e-6)
    return list(runs),scores,{'n':len(qids),'docs':len(docs),'terms':int((idf>0).sum()),'postings':tf.nnz,
                              'ndcg':dict(zip(runs,scores.mean(1).tolist()))}


if __name__=='__main__':
    path=Path(sys.argv[1] if len(sys.argv)>1 else 'm24/lexical.json')
    if path.exists(): raise FileExistsError(path)
    rec=dict(s.out,script_sha=s.sha_file(__file__),method='Untrained, per-collection posting aggregates for retrieval. No export.')
    rng=np.random.default_rng(20261211)
    boot=[]
    for d in s.cache:
        names,metric,row=compare(d,s.enc)
        print(d,row,flush=True)
        rec['sets'][d]=row
        bs=np.zeros((len(names),5000))
        for j in range(0,5000,250):
            bs[:,j:j+250]=(metric-metric[0])[:,rng.integers(0,metric.shape[1],(250,metric.shape[1]))].mean(2)
        boot.append(bs)
    rec['mean']={k:float(np.mean([r['ndcg'][k] for r in rec['sets'].values()])) for k in names}
    rec['delta_CI95_vs_zero']={k:np.quantile(v,[.025,.975]).tolist() for k,v in zip(names,np.mean(boot,axis=0))}
    print(rec['mean'],rec['delta_CI95_vs_zero'])
    path.write_text(json.dumps(rec,indent=2)+'\n')
