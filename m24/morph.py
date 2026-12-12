"""Offline sharing between simple inflections. No runtime stemmer."""
import json
import numpy as np
from universal import LEX, BASE, compile_models, get_vectors, sha
from contrast import unit


def neighbors():
    vocab = json.loads((BASE/"tokenizer.json").read_text())["model"]["vocab"]
    edges = set()
    for word,i in vocab.items():
        if i<LEX.start or not word.isascii() or not word.isalpha() or len(word)<3:
            continue
        options = [word+s for s in ("s","es","ed","ing")]
        if word.endswith("e"):
            options.extend([word+"d",word[:-1]+"ing"])
        if word.endswith("y"):
            options.extend([word[:-1]+"ies",word[:-1]+"ied"])
        for other in options:
            if other in vocab:
                edges.add((i,vocab[other]))
    suffix = [i-LEX.start for word,i in vocab.items() if word.startswith("##") and i>=LEX.start]
    return np.array(sorted(edges)).T, suffix


def variants(w,inputs):
    inputs.update(training=sha(__file__),unit=sha("m24/contrast.py"))
    d,inputs["lex_doc"] = get_vectors("lex_doc")
    (a,b), suffix = neighbors()
    x = w[LEX]
    for scale in (.75,1.25):
        y = x.copy()
        y[suffix]*=scale
        yield f"suffix{scale}",y
    v = unit(d[LEX]-d[LEX].mean(0))
    a,b = a-LEX.start,b-LEX.start
    cosine = (v[a]*v[b]).sum(1)
    z = unit(x)
    for key,mask in [("spelling",cosine>=-1.01),("agreement",cosine>=.65)]:
        i,j = a[mask],b[mask]
        inputs[key] = len(i)
        total = np.zeros_like(x)
        np.add.at(total,i,z[j])
        np.add.at(total,j,z[i])
        ids = np.unique(np.r_[i,j])
        for mix in (.25,.5):
            y = x.copy()
            y[ids] = unit((1-mix)*z[ids]+mix*unit(total[ids]))*np.linalg.norm(x[ids],axis=1,keepdims=True)
            yield f"{key}{mix}",y


if __name__ == "__main__":
    compile_models("u3",variants)
