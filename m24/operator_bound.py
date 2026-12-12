"""D16. Necessary capacity of a fixed directional trigger, before fitting."""
from pathlib import Path
import re
import numpy as np
from public_words import sha,read,save
from public_eval import TASKS,receipt,load_task

PAIRS = {"from":{"to","into"},"replace":{"with","by"},"substitute":{"for"}}
for word in "convert change translate transform transfer migrate move turn".split():
    PAIRS[word] = {"to","into"}
COMPARISON = set("more less greater higher lower earlier later faster slower bigger smaller older younger".split())
INFIX = set("before after cause causes caused".split())


def trigger(text):
    words = re.findall("[a-z0-9]+",text.lower())
    for i,k in enumerate(words):
        if k in PAIRS and any(j in PAIRS[k] for j in words[i+2:-1]):
            return True
        if i and k in INFIX and i+1<len(words):
            return True
        if i and k in COMPARISON and i+2<len(words) and words[i+1]=="than":
            return True
    return False


def main():
    for t in ("convert x into y","from 1 to 2","x faster than y","replace A with B","a causes b"):
        assert trigger(t)
    for t in ("from a to","a to b","from to a","higher than B","x causes",""):
        assert not trigger(t)
    parent = read(Path("m24/u52.json"))
    d = np.log(2.)/np.log(np.arange(2,12))
    info = dict(script=sha(__file__),u52=sha("m24/u52.json"),eval=sha("m24/public_eval.py"),tasks={},
                label="Exploratory coverage bound. No new model.")
    if sha("m24/u52.npz")!=parent["paired"]:
        raise ValueError("hits")
    with np.load("m24/u52.npz") as f:
        for task in TASKS:
            ref,inputs,base = receipt(task)
            _,texts,ids,_,meta = load_task(task)
            if meta!=inputs or ref!=parent["tasks"][task]["ref"]:
                raise ValueError("task")
            np.testing.assert_array_equal(ids,base["qids"])
            scores = {}
            for k,hits in (("trim",f[task+"_trim"]),("v1",base["v1"])):
                scores[k] = (np.unpackbits(hits,axis=1)[:,:10]*d).sum(1)/d.cumsum()[base["ideal_count"].astype(int)-1]
                np.testing.assert_allclose(scores[k].mean(),parent["tasks"][task]["ndcg"][k],atol=1.e-12,rtol=0.)
            mask = np.array(list(map(trigger,texts)))
            gain = float(((1-scores["trim"])*mask).mean())
            info["tasks"][task] = dict(n=len(ids),matched=int(mask.sum()),cap=gain,
                perfect=float((np.where(mask,1.,scores["trim"])-scores["v1"]).mean()))
    info["ceiling"] = float(np.mean([r["perfect"] for r in info["tasks"].values()]))
    info["increment"] = float(np.mean([r["cap"] for r in info["tasks"].values()]))
    np.testing.assert_allclose(info["ceiling"]-info["increment"],parent["changes"]["trim minus v1"][0],atol=1.e-12)
    save(Path("m24/d16.json"),info)
    print(info)


if __name__=="__main__":
    main()
