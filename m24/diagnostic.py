"""Exploratory arithmetic on published aggregate and per-query receipts. Run from repo root with .venv/bin/python."""
import json, sys, hashlib, subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0, "m15src")
from common import EVAL12, m20_rows
meta = {"status":"exploratory, post hoc, known-test, exact nDCG@10", "repo":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(), "inputs":{}}
def read(path):
    b=Path(path).read_bytes()
    meta["inputs"][path]=hashlib.sha256(b).hexdigest()
    return json.loads(b)
m = read("m17/screen_decision_2026-09-12.json")
arms = {a:r["per_component"] for a,r in m["per_arm"].items()}
arms['v1']=m['reference']['v1_per_component']
contrast={}
for a,b in [('L','C'),('VL','V'),('V','C'),('VL','L'),('VL-A','VL'),('L','v1'),('C','v1')]:
    delta={k:arms[a][k]-arms[b][k] for k in arms[b]}
    contrast[a+' minus '+b] = dict(macro=np.mean(list(delta.values())),forums=np.mean([v for k,v in delta.items() if k.startswith("cqadup-")]),components=delta)
meta["m17_from_rounded_components"]=contrast
print("M17",[(k,round(v['macro'],6),round(v['forums'],6)) for k,v in contrast.items()])
rows={}
for d in EVAL12:
    scores=[]
    for system in ["zero-dense","stella-query","nano-dense","bm25"]:
        s,f=m20_rows(d,system)
        meta['inputs'][f["path"]]=f["sha256"]
        if not scores: ids=sorted(s)
        assert sorted(s)==ids
        scores.append([s[i] for i in ids])
    z,t,n,b=np.array(scores)
    assert (np.array(scores)>=0).all() and (np.array(scores)<=1.000001).all()
    a={"n":len(z),"zero":z.mean(),"stella":t.mean(),"nano":n.mean(),"bm25":b.mean()}
    for title,x,y in [('stella',t,n),('nano',n,t)]:
        win=(x>0)&(z==0)
        lose=(x==0)&(z>0)
        both=(x>0)&(z>0)
        gain=np.where(win,x,0).mean()
        lost=np.where(lose,z,0).mean()
        shared=np.where(both,x-z,0).mean()
        assert np.isclose(gain-lost+shared,(x-z).mean())
        for key,v in dict(gap=(x-z).mean(),miss_gain=gain,reverse=lost,net_miss=gain-lost,both_hit_delta=shared,miss_rate=win.mean(),reverse_rate=lose.mean(),miss_also_other_dense=np.mean(win&(y>0)),miss_also_bm25=np.mean(win&(b>0)),miss_gain_also_bm25=np.mean(x*win*(b>0)),miss_gain_also_other_dense=np.mean(x*win*(y>0)),zero_wins=np.mean(z>x),other_wins=np.mean(z<x)).items(): a[title+"_"+key]=v
    rows[d]=a
    print(d,*(round(v,4) for v in [a['stella_gap'],a['stella_net_miss'],a['stella_both_hit_delta'],a['nano_gap'],a['nano_net_miss']]))
meta["datasets"]=rows
meta["macro"]={k:np.mean([r[k] for r in rows.values()]) for k in a if k!='n'}
meta["queries"]=sum(r['n'] for r in rows.values())
print(meta["queries"],meta["macro"])
for who in ['stella','nano']:
    shares=[sum(r[who+'_net_miss'] for d,r in rows.items() if d!=ex)/sum(r[who+'_gap'] for d,r in rows.items() if d!=ex) for ex in rows]
    meta[who+"_leave_one_dataset_out_net_share_range"]=[min(shares),max(shares)]
    print(who,min(shares),max(shares))
Path(__file__).with_name("diagnostic.json").write_text(json.dumps(meta,indent=2)+"\n")
# Only these six known-test sets. Read existing labels to isolate rank changes for one judged relevant document.
from common import _six_access_trail
from collections import Counter
counts=Counter()
for d in ['scifact','nfcorpus','fiqa','scidocs','arguana','trec-covid']:
    _six_access_trail(d)
    fixture=read('results/frozen_eval/'+d+'.json')
    zs=m20_rows(d,'zero-dense')[0]
    ts=m20_rows(d,'stella-query')[0]
    assert set(fixture["queries"])==set(zs)==set(ts)
    single=[q for q in zs if sum(v>0 for v in fixture['qrels'][q].values())==1]
    shared=[q for q in single if zs[q]>0 and ts[q]>0]
    def rank(v):
        r=int(round(2**(1/v)-1))
        assert 1<=r<=10 and np.isclose(v,1/np.log2(1+r))
        return r
    report=Counter(total=len(zs),single=len(single),both=len(shared),zero_only=sum(zs[q]>0 and ts[q]==0 for q in single),stella_only=sum(ts[q]>0 and zs[q]==0 for q in single),short=sum(len(t.split())<=3 for t in fixture['queries'].values()))
    for q in shared:
        j,k=rank(zs[q]),rank(ts[q])
        report["stella_higher" if k<j else "zero_higher" if j<k else "tied"]+=1
        report["stella_promotes_to_first"]+=int(j>1 and k==1)
        report["zero_promotes_to_first"]+=int(k>1 and j==1)
    print(d,report)
    counts.update(report)
    meta.setdefault('single_judged_relevant',{})[d]=dict(report)
meta['single_judged_relevant']['pooled']=dict(counts)
print(counts)
Path(__file__).with_name("diagnostic.json").write_text(json.dumps(meta,indent=2)+"\n")
