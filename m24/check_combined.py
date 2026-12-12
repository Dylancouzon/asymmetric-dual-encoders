"""Recompute all U14+U7 flags without using the C++ predictor or exact-search helper."""
import json
from pathlib import Path
import numpy as np
from blocks import tokenize
from screen import TextEmbedding,TASKS,load_task
from universal import ROOT,sha


def rules(model,bags):
    # Direct traversal of 4096 trees in parallel per row.
    nodes = model.reshape(4096,512)
    output = []
    for bag in bags:
        ids = bag[1:-1]
        feats = set(ids)
        for a,b in zip(ids,ids[1:]):
            feats.add(30522+((a*2654435761^b*2246822519)%8192))
        if ids:
            feats.update((38714+ids[0]%1024,39738+ids[-1]%1024))
        feats.add(40762+min(len(ids),31))
        bits = np.zeros(40794,dtype="i4")
        bits[list(feats)] = 1
        pos = np.ones(4096,dtype="i4")
        row = np.arange(4096)
        for _ in range(8):
            test = nodes["test"][row,pos]
            pos = np.where(test<0,pos,pos*2+bits[test])
        if (nodes["test"][row,pos]>=0).any():
            raise ValueError("depth")
        leaf = nodes["value"][row,pos].reshape(1024,4)
        output.append(((leaf[:,0]+leaf[:,1])+leaf[:,2])+leaf[:,3])
    return np.stack(output)


def main():
    source = Path("m24/u14_repeat.json")
    rec = json.loads(source.read_text())
    m = ROOT/"u7/correction.npy"
    folder = ROOT/"words/word"
    if (sha("m24/u7.json")!=rec["u7"] or sha(m)!=json.loads(Path("m24/u7.json").read_text())["training"]["models"]["correction"]["sha"] or
        sha(source.with_suffix(".npz"))!=rec["paired"] or
        any(sha(folder/k)!=v for k,v in rec["artifacts"]["word"].items())):
        raise ValueError("weights")
    report = dict(script=sha(__file__),parent=sha(source),mismatches={},n={})
    model = np.load(m)
    encoder = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(folder.resolve()),local_files_only=True)
    tok = tokenize()
    with np.load(source.with_suffix(".npz")) as ref:
        for task in TASKS:
            d,texts,_,gold,_ = load_task(task)
            x = np.stack(list(encoder.query_embed(texts,batch_size=64)))
            x += rules(model,[e.ids for e in tok.encode_batch_fast(texts)])
            x /= np.linalg.norm(x,axis=1)[:,None]
            top = []
            for i in range(0,len(x),512):
                scores = x[i:i+512]@d.T
                # Select candidates then preserve ascending document index at the boundary.
                threshold = np.partition(scores,-10,axis=1)[:,-10]
                for row,cut in zip(scores,threshold):
                    idx = np.flatnonzero(row>=cut)
                    top.append(idx[np.lexsort((idx,-row[idx]))[:10]])
            flags = np.array([np.isin(row,g) for row,g in zip(top,gold,strict=True)])
            saved = np.unpackbits(ref[task+"_combined"],axis=1)[:,:10]
            report["mismatches"][task] = int(np.sum(flags!=saved))
            report["n"][task] = len(x)
            print(task,len(x),report["mismatches"][task],flush=True)
            np.testing.assert_array_equal(flags,saved)
    with open("m24/check_combined.json","x") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    main()
