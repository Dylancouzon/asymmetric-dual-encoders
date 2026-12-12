"""Exact, exploratory evaluation of frozen int8 bundles through FastEmbed."""
from pathlib import Path
import hashlib
import json
import sys
import platform
import subprocess
import numpy as np
import fastembed.text.static_embedding as static
from fastembed import TextEmbedding
import forums
import prepare
from universal import BASE, MODEL, ROOT, TOK, sha

TASKS = ("squad","esci",*forums.FORUMS)
discount = 1/np.log2(np.arange(2,12))


def load_task(task):
    docs,queries,qids,gold,note = (forums.forum if task in forums.FORUMS else prepare.dataset)(task)
    d,rec = prepare.get_vectors(task)
    if not (len(queries)==len(qids)==len(set(qids))==len(gold) and all(gold)):
        raise ValueError("incomplete labels")
    h = hashlib.sha256()
    for t in docs:
        h.update(t.encode("utf-8","surrogatepass")+b"\0")
    if rec["doc_order"] != h.hexdigest() or any(rec[k]!=v for k,v in note.items()):
        raise ValueError("development data changed")
    return d,queries,qids,gold,rec


def exact(q,d,gold):
    # Stable order breaks ties by document ID. All labels are binary.
    if q.shape != (len(gold),1024) or not np.allclose(np.linalg.norm(q,axis=1),1.,atol=1e-5):
        raise ValueError("invalid query matrix")
    top = np.vstack([np.argsort(-(q[i:i+512]@d.T),axis=1,kind="stable")[:,:10]
                     for i in range(0,len(q),512)])
    hits = np.asarray([[k in g for k in row] for row,g in zip(top.tolist(),gold,strict=True)])
    ideal = np.cumsum(discount)[[min(10,len(g))-1 for g in gold]]
    return hits, (hits@discount)/ideal


def run(tag,out,tasks=TASKS):
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    pack = ROOT/tag
    manifest = json.loads((pack/"manifest.json").read_text())
    if manifest["models"].get("v1")!=MODEL:
        raise ValueError("invalid comparator")
    record = dict(label="Exploratory development only. No confirmation.",manifest=manifest,
                  git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  numpy=np.__version__,python=platform.python_version(),fastembed_static=sha(static.__file__),
                  scripts={f:sha(Path(__file__).parent/f) for f in ["screen.py","prepare.py","forums.py","universal.py"]},
                  tasks={})
    pairs = {}
    for task in tasks:
        d,queries,qids,gold,rec = load_task(task)
        scores = {}
        pairs[task+"_qids"] = np.array(qids)
        pairs[task+"_ideal_count"] = np.array([min(len(g),10) for g in gold],"u1")
        for arm,digest in manifest["models"].items():
            p = BASE if arm=="v1" else pack/arm
            if sha(p/"model.safetensors")!=digest or sha(p/"tokenizer.json")!=TOK:
                raise ValueError("model mismatch")
            encoder = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(p.resolve()),
                                    local_files_only=True)
            q = np.stack(list(encoder.query_embed(queries,batch_size=64)))
            hits,values = exact(q,d,gold)
            if arm=="v1":
                baseline = values
            pairs[task+"_"+arm] = np.packbits(hits,axis=1)
            scores[arm] = dict(ndcg10=float(values.mean()),delta=float((values-baseline).mean()),
                               wins=int((values>baseline).sum()),losses=int((values<baseline).sum()))
            print(task,arm,round(scores[arm]["ndcg10"],6),round(scores[arm]["delta"],6),flush=True)
        record["tasks"][task] = dict(inputs=rec,scores=scores)
    with out.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f,**pairs)
    record["paired_sha256"] = sha(out.with_suffix(".npz"))
    with out.open("x") as f:
        json.dump(record,f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    run(sys.argv[1],Path(sys.argv[2]),sys.argv[3:] or TASKS)
