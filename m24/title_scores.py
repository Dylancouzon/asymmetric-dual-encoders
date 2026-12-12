"""U37. Substitute independent Wikipedia single-word probes before frozen fallback."""
from collections import Counter
import json
import numpy as np
from safetensors.numpy import load_file
from dict_inputs import split
from directions import norm
from prepare import get_vectors
from probe_scores import evaluate
from rank_loss import compact_design
from screen import TASKS,TextEmbedding
from title_input import OUT,NAME,SOURCE,N,ROOT,sha,Path,tokenize
from unseen_repeat import sum_rows
from word_check import Frozen
from word_repeat import digest

DIAGONAL = ROOT/"wide/diagonal"


def build(rec,model):
    job = json.loads((OUT/"titles.json").read_text())
    report = json.loads((OUT/"teacher.json").read_text())
    lex,meta = get_vectors("lex_query")
    if (job["script"]!=sha("m24/title_input.py") or job["sha"]!=SOURCE or sha(OUT/NAME)!=SOURCE
        or job["data"]!=sha(OUT/"title_ids.npz") or job["terms"]!=sha(OUT/"terms.json")
        or job["teacher"]!=sha("m7src/teacher.py") or job["helper"]!=sha("m24/dict_worker.py")
        or job["u16"]!=sha("m24/u16.json") or job["n"]!=N or report["source"]!=sha(OUT/"titles.json")
        or report["script"]!=sha("m24/title_worker.py") or report["sha"]!=sha(OUT/"title_y.npy")
        or report["prefix"]!=meta["prefix"] or job["rev"]!=meta["revision"]
        or min(report["agreement"],report["aligned"])<.999):
        raise ValueError("probe")
    rec.update(job=job,worker=report,lex=meta)
    with np.load(OUT/"title_ids.npz") as f:
        ids,ptr = f["ids"],f["ptr"]
    t = np.load(OUT/"title_y.npy",mmap_mode="r")
    keys = json.loads((OUT/"terms.json").read_text())
    if t.shape!=(N,1024) or len(keys)!=N or len(ptr)!=N+1:
        raise ValueError("size")
    table = np.empty(t.shape,"i1")
    scale = np.empty(N,"f")
    vocab = {}
    original = tokenize()
    for start in range(0,N,4096):
        names = [w for w,_ in keys[start:start+4096]]
        for j,e in enumerate(original.encode_batch_fast(names)):
            i = start+j
            group = tuple(ids[ptr[i]:ptr[i+1]].tolist())
            if e.ids[1:-1]!=list(group) or group in vocab or model.tok.token_to_id(names[j]) is not None:
                raise ValueError("piece mapping")
            vocab[group] = len(model.w)+i
            a = sum_rows(group,model.w)
            mag = np.linalg.norm(a+model.w[101]+model.w[102])
            value = a+.5*mag*(t[i]-lex[list(group)].mean(0))
            scale[i] = max(np.max(np.abs(value)),1.e-9)/127
            table[i] = np.rint(value/scale[i]).clip(-127,127).astype("i1")
        if start%32768==0:
            print("building",start+len(names),flush=True)
    path = OUT/"additional.npz"
    with path.open("xb") as f:
        np.savez(f,embeddings=table,weights=scale,ids=ids,ptr=ptr)
    rec.update(added_sha=sha(path),added_bytes=path.stat().st_size)
    return vocab,table*scale[:,None]


def load(rec):
    model = Frozen()
    m = json.loads(Path("m24/u33.json").read_text())
    if m["paired"]!=sha("m24/u33.npz") or digest(DIAGONAL)!=m["artifacts"]["diagonal"]:
        raise ValueError("reference")
    rec.update(script=sha(__file__),u33=sha("m24/u33.json"),coverage={},
               deps={k:sha("m24/"+k+".py") for k in ("word_check","unseen_repeat","dict_inputs","rank_loss")})
    vocab,extra = build(rec,model)
    tbl = load_file(DIAGONAL/"model.safetensors")
    tables = {"ends":model.w,"diagonal":tbl["embeddings"]*tbl["weights"][:,None]}
    fe = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(DIAGONAL.resolve()),local_files_only=True)
    cont = [key.startswith("##") for key in model.labels]
    def encode(task,texts,z):
        _,rows,x,c,d,l = model.components(texts)
        changed = []
        after = []
        substitutions = Counter()
        for i,row in enumerate(rows):
            new = [101]
            for group in split(row,cont):
                if group in vocab:
                    new.append(vocab[group])
                    substitutions[group] += 1
                else:
                    new.extend(group)
            new.append(102)
            if new!=row:
                changed.append(i)
            after.append(new)
        ids = np.asarray(changed,"i4")
        if not len(ids):
            raise ValueError("no coverage")
        # Extra rows act as complete words. Append non-continuation labels for this pass.
        before = compact_design(rows,len(model.w))
        after_rows = [after[i] for i in changed]
        design = compact_design(after_rows,len(model.w)+N)
        old,added = design[:,:len(model.w)],design[:,len(model.w):]
        model.labels.extend(["new"]*N)
        try:
            remaining = np.stack([model.adjustment(row) for row in after_rows])
        finally:
            del model.labels[len(model.w):]
        meta = dict(queries=len(ids),distinct=len(substitutions),occurrences=sum(substitutions.values()),
                    fallback_before=int((d!=0).any(1).sum()),
                    fallback_after=int((d!=0).any(1).sum()-(d[ids]!=0).any(1).sum()+(remaining!=0).any(1).sum()))
        rec["coverage"][task] = meta
        result = {}
        for k,w in tables.items():
            raw = before@w
            query = x if k=="ends" else np.stack(list(fe.query_embed(texts,batch_size=64)))
            np.testing.assert_allclose(norm(raw),query,atol=1.e-6)
            result[k] = model.finish(query,c,d,np.linalg.norm(raw,axis=1,keepdims=True))
            value = old@w+added@extra+remaining
            out = result[k].copy()
            out[ids] = norm(norm(value)+c[ids])
            for j in range(min(32,len(ids))):
                direct = np.zeros(1024,"d")
                for a,count in Counter(after_rows[j]).items():
                    direct += np.sqrt(count)*(w[a] if a<len(w) else extra[a-len(w)])
                np.testing.assert_allclose(out[ids[j]],norm(norm(direct+remaining[j])+c[ids[j]]),atol=1.e-6)
            result[k+"_title"] = out
        np.testing.assert_allclose(result["ends"],model.finish(x,c,d,l),atol=1.e-6)
        return result
    return encode


if __name__=="__main__":
    evaluate("u37",load,[(a+"_title",b) for a in ("ends","diagonal") for b in (a,"v1")]+
             [("diagonal_title","ends_title")])
    with np.load("m24/u37.npz") as new,np.load("m24/u33.npz") as ref:
        for task in TASKS:
            for k in ("ends","diagonal"):
                np.testing.assert_array_equal(new[task+"_"+k],ref[task+"_"+k])
