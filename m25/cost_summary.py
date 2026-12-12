"""Median of three per-run statistics. Keep recall diagnostic separate."""
from nano import ROOT,sha,save,read
from providers import MAIN,CPU,CORE
import numpy as np
import sys


def aggregate(candidate):
    f=ROOT/"r2"/("m6-timing" if candidate=="M6" else "both-timing")/"report.json"
    r=read(f)
    assert r["worker"]==sha("m25/serve.py") and r["source"]==sha("m25/retained_cost.py")
    assert len(r["runs"])==(30 if candidate=="M6" else 42) and len({v["panel"] for v in r["runs"]})==1
    report=dict(input=sha(f),source=sha(__file__),groups={})
    for version in ("0.9.1",MAIN):
        for provider in (CPU,CORE):
            group={}
            for arm in (("nano",candidate,"bge") if provider==CPU else ("nano",candidate)):
                runs=[v for v in r["runs"] if (v["revision"],v["model"],v["provider"])==(version,arm,provider)]
                assert sorted(v["repeat"] for v in runs)==[0,1,2] and all(v["n"]==128 for v in runs)
                keys="process_baseline added incremental_peak total_rss peak server_rss bytes cold_first_vector_ms load_ms token_ms first_ms reads faults".split()
                if "batch16_ms" in runs[0]:
                    keys.append("batch16_ms")
                if arm=="bge":
                    keys.append("encode_ms")
                else:
                    keys.append("ann_overlap")
                med=lambda xs:np.median(xs,axis=0).tolist()
                stats={k:med([v[k] for v in runs]) for k in keys}
                if arm!="bge":
                    for c in ("1","4"):
                        stats[c]={k:med([v[c][k] for v in runs]) for k in ("encode_ms","total_ms","qps")}
                group[arm]=stats
            a,b=group["nano"],group[candidate]
            ratio={k:b[k]/a[k] for k in ("cold_first_vector_ms","incremental_peak","bytes")}
            criteria=[v<=1.2 for v in ratio.values()]
            for c in ("1","4"):
                lat=(np.array(b[c]["total_ms"])/a[c]["total_ms"]).tolist()
                qps=b[c]["qps"]/a[c]["qps"]
                ratio[c]=dict(total_ms=lat,qps=qps)
                criteria.extend([max(lat)<=1.15,qps>=.9])
            if provider==CPU:
                ratio["bge_encode"]=b["1"]["encode_ms"][0]/group["bge"]["encode_ms"][0]
                criteria.append(ratio["bge_encode"]<=1.25)
            group["ratios"]=ratio
            group["measured_limits_met"]=all(criteria)
            report["groups"][version+"/"+provider]=group
            print(version[:7],provider,ratio,all(criteria))
    save(ROOT/"r2"/f"{candidate}_cost_summary.json",report)


if __name__=="__main__":
    for name in (("M6",) if sys.argv[1:]==["M6"] else ("C4","K2")):
        aggregate(name)
