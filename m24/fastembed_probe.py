"""Validate static FastEmbed and compare warm, single-text latency on the same real queries."""
import json
import sys
import time
import tempfile
from types import MethodType
from pathlib import Path
import platform
import subprocess

import numpy as np
from safetensors.numpy import save_file

import shared as s
from fold import fold, inputs, calibrate
from lexical import postings
from fast_path import single_raw_embed
from fastembed import TextEmbedding
import fastembed
import onnxruntime as ort

MODE=sys.argv[1]
assert MODE in ('stable','main')
DEST=Path(sys.argv[2]) if len(sys.argv)>2 else Path(f'm24/fastembed_{MODE}.json')
if DEST.exists():
    raise FileExistsError(DEST)
NAME='Qdrant/constella-zero'
REF={'stable':'60bf6e9372c51733cad378d4c08d53c3ff7f5411','main':'523b86d6532c02ef60631d4936533ba02c455d6f'}[MODE]

def load(path):
    extra={'threads':1,'providers':['CPUExecutionProvider']} if MODE=='stable' else {}
    return TextEmbedding(NAME, specific_model_path=str(path), local_files_only=True, **extra)

def optimize(obj):
    inner=obj.model
    assert type(inner).__name__=='SqrtTfStaticEmbedding'
    inner.raw_embed=MethodType(single_raw_embed,inner)
    return obj

def one(obj,text):
    return next(obj.query_embed(text))

def test():
    result={'code':REF,'package_file':s.sha_file(fastembed.__file__),
            'python':platform.python_version(),'cpu':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
            'numpy':np.__version__,'ort':ort.__version__,'script':s.sha_file(__file__),'fast_path':s.sha_file('m24/fast_path.py')}
    data,docs=inputs("fiqa")
    texts=data['q_texts']
    nq=s.load_public('nq',with_corpus=False)['q_texts']
    fixtures=['','  ','k8s','[UNK]','a '*1024,'🧮','Paris to Rome','s3 s3 s3 s3','AB測試','hello '+'你好 '*257]
    all_texts=texts+nq+fixtures
    result.update(n=len(texts),checks=len(all_texts),rounds=7,batch_size=1)
    models={'released':load(s.snap)}
    expected={'released':s.enc}
    result['implementation']=type(models['released'].model).__name__
    if MODE=='main':
        rows,idf,_=postings(s.enc,data['doc_texts'],docs)
        table,info=fold(s.enc,rows*idf[:,None],calibrate())
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'tokenizer.json').write_bytes((s.snap/'tokenizer.json').read_bytes())
            # The maximum absolute code in a nonzero quantized row is 127.
            scale=np.maximum(np.max(abs(table.rows),axis=1),1e-12)/127
            codes=np.rint(table.rows/scale[:,None]).clip(-127,127).astype('int8')
            save_file({'embeddings':codes,'weights':scale},str(p/'model.safetensors'))
            result['safetensors_bytes']=(p/'model.safetensors').stat().st_size
            models.update(folded=load(p),optimized=optimize(load(p)),released_optimized=optimize(load(s.snap)))
            expected.update(folded=table,optimized=table,released_optimized=s.enc)
        result['fold']=info
    parity={}
    for key,m in models.items():
        ref=expected[key].encode(all_texts)
        out=np.stack([one(m,q) for q in all_texts])
        batched=np.stack(list(m.query_embed(all_texts,batch_size=32)))
        error=float(np.max(abs(out-ref)))
        batch_error=float(np.max(abs(batched-ref)))
        print(key,error,batch_error,flush=True)
        assert max(error,batch_error)<1.e-5
        parity[key]=dict(single_max_abs=error,batch_max_abs=batch_error)
        if key=='optimized':
            pred=s.score(out[:len(texts)],data['q_ids'],docs,data['doc_ids'],data['qrels'])
            result['optimized_fiqa']=float(np.mean([pred.get(x,0.) for x in data['q_ids']]))
            target=json.loads(Path('m24/fold.json').read_text())['sets']['fiqa']['ndcg']['folded_int8']
            assert abs(result['optimized_fiqa']-target)<.0001
    result['parity']=parity
    rng=np.random.default_rng(20261211)
    names=list(models)
    lat={k:[] for k in names}
    for k in names:
        for q in texts[:128]:
            one(models[k],q)
    for _ in range(7):
        order=rng.permutation(len(texts))
        for j in range(0,len(order),32):
            for k in rng.permutation(names):
                m=models[k]
                for i in order[j:j+32]:
                    text=texts[i]
                    t=time.perf_counter_ns()
                    one(m,text)
                    lat[k].append((time.perf_counter_ns()-t)/1000.)
    result['microseconds']={k:dict(zip(['p50','p95','p99'],np.percentile(v,[50,95,99]).tolist())) for k,v in lat.items()}
    print(result)
    DEST.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    test()
