"""Repeat labels alone with final training drift matched to each full teacher run."""
import json
import sys
import numpy as np

import listwise as l
from universal import ROOT, LEX, compile_models, sha


def match(tag):
    if tag not in ("u5","u5b","u5c"):
        raise ValueError(tag)
    original = ROOT/tag/"manifest.json"
    src = json.loads(original.read_text())["inputs"]
    l.BANK = ROOT/("paragraphs" if tag=="u5" else "paragraphs_"+tag[-1])

    def variants(w,record):
        rec,x,y,d,_ = l.load()
        if rec!=src["data"] or src["training"]!=sha("m24/listwise.py"):
            raise ValueError("training input changed")
        freq = np.asarray(x.power(2).sum(axis=0)).ravel()
        active = (freq>0)&(np.arange(len(w))>=LEX.start)
        pre = np.where(active,1/np.sqrt(np.maximum(1,freq)),0)[:,None]
        radius = .1*np.linalg.norm(w,axis=1,keepdims=True)
        target = src["runs"]["every"]["drift"]
        hard = d[y]
        yes,no = np.ones(len(y),"f"),np.zeros(len(y),"f")
        def fit(rate):
            a = w.copy()
            for _ in range(src["steps"]):
                delta = a-w-rate*pre*l.gradient(x,a,d,hard,hard,yes,no)
                a = w+delta*np.minimum(1,radius/np.maximum(1e-8,np.linalg.norm(delta,axis=1,keepdims=True)))
            drift = float(np.linalg.norm((a-w)[active])/np.linalg.norm(w[active]))
            return drift,a
        lo,hi = 0,src["lr"]*3
        for _ in range(14):
            lr = (lo+hi)/2
            drift,a = fit(lr)
            if abs(drift-target)<1e-5:
                break
            if drift>target:
                hi = lr
            else:
                lo = lr
        if abs(drift-target)>=1e-5:
            raise ValueError("drift target missed")
        record.update(training=sha(__file__),initial_run=sha(original),lr=lr,target=target,actual=drift)
        print(tag,lr,target,drift,flush=True)
        yield "matched",a[LEX]
    compile_models(tag+"_match",variants)


if __name__=="__main__":
    match(sys.argv[1])
