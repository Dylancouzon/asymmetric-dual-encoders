"""D13. Partition previously measured gains without collecting new probes."""
from pathlib import Path
import numpy as np
from public_words import tokenizer,read,save,sha
from public_eval import TASKS,receipt
from screen import load_task

CONTRASTS = [("u42_replay","public","v1"),("u43","weighted","public"),("u45","complete","public"),
             ("d12","public_exact","public"),("d12","public_approx","public"),("d12","joint_approx","joint")]


def main():
    tok = tokenizer()
    cont = np.array([tok.id_to_token(k).startswith("##") for k in range(tok.get_vocab_size())])
    rec = dict(label="Diagnostic only. Development. No deployable pair oracle.",script=sha(__file__),
               sources={},tasks={},changes={})
    mean = {}
    for task in TASKS:
        _,texts,ids,gold,meta = load_task(task)
        ref,old,base = receipt(task)
        if old!=meta:
            raise ValueError("inputs")
        np.testing.assert_array_equal(ids,base["qids"])
        split = np.array([cont[e.ids].any() for e in tok.encode_batch_fast(texts)])
        if not split.any() or split.all():
            raise ValueError("partition")
        w = np.log(2.)/np.log(np.arange(2,12))
        ideal = w.cumsum()[base["ideal_count"].astype(int)-1]
        info = rec["tasks"][task] = dict(n=len(ids),split=int(split.sum()),changes={})
        for tag,a,b in CONTRASTS:
            p = Path("m24")/tag
            r = read(p.with_suffix(".json"))
            if r["paired"]!=sha(p.with_suffix(".npz")) or r["tasks"][task]["ref"]!=ref:
                raise ValueError("reference")
            rec["sources"][tag] = sha(p.with_suffix(".json"))
            with np.load(p.with_suffix(".npz")) as f:
                def score(name):
                    x = base["v1"] if name=="v1" else f[task+"_"+name]
                    return (np.unpackbits(x,axis=1)[:,:10]*w).sum(1)/ideal
                d = score(a)-score(b)
            key = f"{tag} {a} minus {b}"
            contribution = np.array([d[~split].sum(),d[split].sum()])/len(d)
            np.testing.assert_allclose(contribution.sum(),r["tasks"][task]["ndcg"][a]-r["tasks"][task]["ndcg"][b],atol=1.e-12)
            info["changes"][key] = dict(plain=float(contribution[0]),split=float(contribution[1]))
            mean.setdefault(key,[]).append(contribution)
    for tag,a,b in CONTRASTS:
        key = f"{tag} {a} minus {b}"
        v = np.mean(mean[key],axis=0)
        r = read(Path("m24")/(tag+".json"))
        np.testing.assert_allclose(v.sum(),r["changes"][f"{a} minus {b}"][0],atol=1.e-12)
        rec["changes"][key] = dict(plain=float(v[0]),split=float(v[1]))
        print(key,v,flush=True)
    save(Path("m24/d13.json"),rec)


if __name__=="__main__":
    main()
