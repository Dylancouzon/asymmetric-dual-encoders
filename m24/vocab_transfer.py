"""Retrospective T1 subsets. No new retrieval, candidate, or selection."""
from pathlib import Path
import numpy as np
import transfer as t
import transfer_data as d
from public_words import N, M, read, save, sha
from term_native import TermZero


def usage(model,text):
    v,seg,*_ = model.encode(text,inspect=True)
    seg = seg[1:-1]
    x = model.tok.encode(text).ids[1:-1]
    a = model.arrays
    extra = short = missing = False
    i = k = 0
    while i<len(x):
        j = i+1
        while j<len(x) and int(a["flags"][x[j]])&256:
            j += 1
        row = seg[k]-N
        if row>=0:
            p,q = a["ptr"][row:row+2]
            if a["piece"][p:q].tolist()!=x[i:j]:
                raise ValueError("term alignment")
            extra = True
            short |= M<=row<M+55709
            k += 1
        else:
            if seg[k:k+j-i]!=x[i:j]:
                raise ValueError("fallback alignment")
            missing |= j-i>1
            k += j-i
        i = j
    if k!=len(seg):
        raise ValueError("unused tokens")
    return v,len(set(seg)),extra,missing,short


def main():
    root = Path("m24")
    ref = read(root/"t1.json")
    if (sha(root/"t1.npz")!=ref["paired"] or sha(root/"u57.json")!=ref["lock"]
        or any(sha(root/k)!=v for k,v in ref["scripts"].items())):
        raise ValueError("source")
    model = TermZero("terms2")
    if model.info!=read(root/"u57.json")["build"]:
        raise ValueError("candidate")
    forms = Path("work/m24/forms/terms.npz")
    if sha(forms)!=read(root/"d20.json")["u48"]:
        raise ValueError("vocabulary")
    with np.load(forms) as f:
        cat = f["cat"]
        np.testing.assert_array_equal(cat,np.repeat([0,1,2,3],[55709,65536,131072,131072]))
        ptr = model.arrays["ptr"][M:]
        np.testing.assert_array_equal(ptr-ptr[0],f["ptr"][:252318])
        np.testing.assert_array_equal(model.arrays["piece"][ptr[0]:],f["ids"][:int(ptr[-1]-ptr[0])])
    result = dict(script=sha(__file__),parent=sha(root/"t1.json"),forms=sha(forms),title=M+65536+131072,
                  enumerated=55709,tasks={})
    with np.load(root/"t1.npz") as f:
        for name in d.TASKS:
            input_file = d.ROOT/("topics.jsonl" if name=="guten" else name+".jsonl")
            if sha(input_file)!=ref["sources"][input_file.name]:
                raise ValueError("queries")
            with input_file.open("rb") as stream:
                queries = d.unique((r["id" if name=="guten" else "_id"],r["text"]) for r in d.jsonl(stream))
            ids = sorted(queries)
            texts = [queries[k] for k in ids]
            meta = ref["tasks"][name]
            if d.digest(ids)!=meta["query_ids"] or d.digest(texts)!=meta["questions"]:
                raise ValueError("order")
            v,count,hit,miss,short = map(np.asarray,zip(*(usage(model,s) for s in texts)))
            if d.digest(v.tolist())!=meta["vectors"]["terms2"]:
                raise ValueError("outputs")
            np.testing.assert_array_equal(count,f[name+"_terms"])
            x = np.column_stack([t.ndcg(f[name+"_"+k],f[name+"_ideal"]) for k in t.MODELS_USED])
            if abs(t.delta_stats(x)["delta"]-ref["results"]["tasks"][name]["delta"])>1e-12:
                raise ValueError("scores")
            result["tasks"][name] = {k:t.delta_stats(x[mask]) if mask.any() else {"n":0}
                    for k,mask in dict(hit=hit,no_hit=~hit,missing=miss,no_missing=~miss,
                                       enumerated=short,no_enumerated=~short).items()}
            print(name,{k:(v["n"],round(v.get("delta",0),5)) for k,v in result["tasks"][name].items()})
    save(root/"vocab_transfer.json",result)


if __name__=="__main__":
    main()
