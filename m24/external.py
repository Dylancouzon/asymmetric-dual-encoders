"""External diagnostics. Both models are frozen. No training or candidate ranking."""
from collections import defaultdict
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from external_data import SETS,source
from prepare import ROOT,sha,dataset
from forums import FORUMS,forum
from screen import exact, TASKS, TextEmbedding, static
from universal import BASE,MODEL,TOK
from compare import bootstrap,SEED


def check_inputs(root,key,texts,meta):
    h = hashlib.sha256()
    for text in texts:
        h.update(text.encode("utf-8","surrogatepass")+b"\0")
    path = root/(key+".npy")
    if sha(path)!=meta[key]["digest"] or h.hexdigest()!=meta[key]["order"]:
        raise ValueError("document or query order")
    return np.load(path)


def run(out):
    if sha(BASE/"model.safetensors")!=MODEL or sha(BASE/"tokenizer.json")!=TOK:
        raise ValueError("model changed")
    model = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(BASE),local_files_only=True)
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.enable_truncation(max_length=512)
    tok.no_padding()
    rng = np.random.default_rng(SEED)
    seen = {}
    normalize = lambda text:" ".join(text.casefold().split())
    for task in TASKS:
        q = (forum if task in FORUMS else dataset)(task)[1]
        seen[task] = set(map(normalize,q))
    pairs,results = {},{}
    for task in SETS:
        root = ROOT/task
        qs,ds,ids,gold,files = source(task)
        rec = json.loads((root/"meta.json").read_text())
        if files!=rec["files"] or rec["rev"]!=SETS[task][0]:
            raise ValueError("file mismatch")
        docs = check_inputs(root,"docs",ds,rec)
        t = check_inputs(root,"queries",qs,rec)
        z = np.stack(list(model.query_embed(qs,batch_size=64)))
        pairs[task+"_ids"] = np.array(ids)
        groups = defaultdict(list)
        for i,enc in enumerate(tok.encode_batch_fast(qs)):
            groups[tuple(sorted(enc.ids))].append(i)
        first = {}
        for i,s in enumerate(ds):
            first.setdefault(s,i)
        keep = sorted(first.values())
        index = {ds[i]:j for j,i in enumerate(keep)}
        remap = [sorted({index[ds[i]] for i in g}) for g in gold]
        conflict = [ix for ix in groups.values() if len({tuple(remap[i]) for i in ix})>1]
        stats = dict(inputs=rec,queries=len(qs),documents=len(ds),unique_docs=len(keep),
            unique_questions=len(set(qs)),unique_bags=len(groups),conflicting_bags=len(conflict),
            queries_in_conflict=sum(map(len,conflict)),
            shared_questions={k:sum(normalize(s) in v for s in qs) for k,v in seen.items()})
        for label,mat,rel in [("full",docs,gold),("unique",docs[keep],remap)]:
            h0,a = exact(z,mat,rel)
            h1,b = exact(t,mat,rel)
            prefix = task+"_"+label
            pairs[prefix+"_v1"] = np.packbits(h0,axis=1)
            pairs[prefix+"_stella"] = np.packbits(h1,axis=1)
            pairs[prefix+"_counts"] = np.array([min(10,len(gr)) for gr in rel],dtype="u1")
            _,boots = bootstrap(task,ids,(b-a)[:,None],rng)
            stats[label] = dict(v1=float(a.mean()),stella=float(b.mean()),delta=float((b-a).mean()),
                                interval=np.percentile(boots,[2.5,97.5]).tolist(),
                                better=int((b>a).sum()),worse=int((b<a).sum()))
        print(task,{k:v for k,v in stats.items() if k!="inputs"},flush=True)
        results[task] = stats
    with out.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,**pairs)
    with out.open("x") as f:
        json.dump(dict(scope="Test only. Exploratory diagnostics.",tasks=results,
          model=MODEL,tokenizer=TOK,fastembed=sha(static.__file__),script=sha(__file__),
          scorer=sha("m24/screen.py"),bootstrap=sha("m24/compare.py"),
          paired=sha(out.with_suffix(".npz"))),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    run(Path(sys.argv[1]))
