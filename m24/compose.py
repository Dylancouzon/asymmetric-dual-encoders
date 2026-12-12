"""Test the actual combined vectors against both parents and v1 on matched queries."""
import json
from pathlib import Path

import numpy as np
from compare import SEED,bootstrap
from directions import norm
from rule_scores import models
from rules import flatten,predict
from screen import load_task,TASKS,exact,TextEmbedding
from universal import ROOT,TOK,sha

TAGS = ("u5_strict","u5b_strict","u5c_strict")
METRICS = ("vs_v1","vs_rules","vs_table")


def run():
    rec,trees,_,tok = models()
    report = dict(script=sha(__file__),u7=sha("m24/u7.json"),training=rec["models"]["correction"],
                  status="Exploratory composition. Same trained rule correction on each separate artifact.",
                  hashes={},tasks={})
    encoders = {}
    for tag in TAGS:
        path = ROOT/tag/"every"
        digest = sha(path/"model.safetensors")
        for half in ("source","forums"):
            record = json.loads(Path(f"m24/{tag}_{half}.json").read_text())
            if digest!=record["manifest"]["models"]["every"] or sha(path/"tokenizer.json")!=TOK:
                raise ValueError("artifact mismatch")
        report["hashes"][tag] = digest
        encoders[tag] = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(path.resolve()),
                                      local_files_only=True)
    rng = np.random.default_rng(SEED)
    paired,points,boots = {},[],[]
    for task in TASKS:
        d,texts,ids,gold,meta = load_task(task)
        x,p = flatten([r.ids for r in tok.encode_batch_fast(texts)])
        correction = predict(trees["correction"],x,p)
        half = "source" if task in ("squad","esci") else "forums"
        with np.load(f"m24/u1_{half}.npz") as f:
            if f[task+"_qids"].tolist()!=ids:
                raise ValueError("order")
            discount = 1/np.log2(np.arange(2,12))
            ideal = discount.cumsum()[f[task+"_ideal_count"]-1]
            def read(hits):
                return np.unpackbits(hits,axis=1)[:,:10]@discount/ideal
            base = read(f[task+"_v1"])
        with np.load("m24/u7.npz") as f:
            rules = read(f[task+"_correction"])
        differences = []
        report["tasks"][task] = {}
        for tag,encoder in encoders.items():
            v = np.stack(list(encoder.query_embed(texts,batch_size=64)))
            with np.load(f"m24/{tag}_{half}.npz") as f:
                if ids!=f[task+"_qids"].tolist():
                    raise ValueError("unmatched labels")
                parent = read(f[task+"_every"])
            hits,combined = exact(norm(v+correction),d,gold)
            paired[task+"_"+tag] = np.packbits(hits,axis=1)
            delta = np.column_stack([combined-base,combined-rules,combined-parent])
            differences.append(delta)
            report["tasks"][task][tag] = dict(zip(METRICS,delta.mean(0).tolist()))
        matrix = np.column_stack(differences+[np.mean(differences,axis=0)])
        points.append(matrix.mean(0))
        boots.append(bootstrap(task,ids,matrix,rng)[1])
        print(task,matrix.mean(0)[-3:],flush=True)
    means = np.mean(points,0)
    ci = np.percentile(np.mean(boots,0),[2.5,97.5],axis=0)
    report["macro"] = {tag:{k:[means[i*3+j],*ci[:,i*3+j]] for j,k in enumerate(METRICS)}
                       for i,tag in enumerate((*TAGS,"mean"))}
    print(report["macro"]["mean"])
    with Path("m24/compose.npz").open("xb") as f:
        np.savez_compressed(f,**paired)
    report["paired"] = sha("m24/compose.npz")
    with Path("m24/compose.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
