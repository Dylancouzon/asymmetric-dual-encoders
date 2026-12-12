"""U32. Rebuild the unprojected U28 control and combine it with fixed U30 estimates."""
import json
from pathlib import Path
import shutil

import numpy as np
from safetensors.numpy import load_file,save_file
from tokenizers import Tokenizer
from directions import norm
from omit_input import PARENT
from orth_input import OUT as SOURCE
from probe_scores import evaluate
from rank_loss import compact_design,export
from screen import TASKS,TextEmbedding
from universal import sha,ROOT
from unseen import UNION
from word_check import Frozen
from word_repeat import digest

OUT = ROOT/"control_repeat"
EXPECTED = ["95a6816e3a5ca1c926e986fcc9d0b46670723ea742e45b427155083cfc583e94",
            "d37de97227d9b0bcf8bc7b41fdb9f2a534d2abafa679b2b57c6bb192530b1edd"]


def prepare(rec):
    ref = json.loads(Path("m24/u28.json").read_text())
    if (ref["job"]["rows"]!=sha(SOURCE/"orth_rows.npz") or ref["paired"]!=sha("m24/u28.npz")
        or ref["worker"]["output"]!=sha(SOURCE/"orth_out.npz") or ref["export"]!=sha("m24/rank_loss.py")
        or ref["job"]["u19"]!=sha("m24/u19.json") or digest(PARENT)!=json.loads(Path("m24/u19.json").read_text())["bundles"]["wp64"]
        or ref["bundles"]["full"]!=digest(SOURCE/"full")):
        raise ValueError("reference")
    a,b = [SOURCE/f"mean{i}.npy" for i in range(2)]
    if [sha(a),sha(b)]!=EXPECTED:
        raise ValueError("return")
    OUT.mkdir(exist_ok=False)
    with np.load(SOURCE/"orth_rows.npz") as f:
        idx = f["idx"]
        w = f["q"][2:]*f["s"][2:,None]
    x,y = np.load(a,mmap_mode="r"),np.load(b,mmap_mode="r")
    with np.load(SOURCE/"orth_out.npz") as f:
        full = f["full"]
        np.testing.assert_array_equal(full,((x[0]+y[0])*.5).astype("f2"))
        np.testing.assert_array_equal(f["early"],x[1].astype("f2"))
        np.testing.assert_array_equal(f["late"],y[1].astype("f2"))
    quant = load_file(PARENT/"model.safetensors")
    scale = np.float32(ref["movement"]["full"]["scale"])
    rec.update(script=sha(__file__),u28=sha("m24/u28.json"),u30=sha("m24/u30.json"),inputs=EXPECTED,
               scale=float(scale),composition=sha("m24/word_check.py"),artifacts={})
    for k,delta in (("control",full),("first",x[0]),("second",y[0])):
        v = w+scale*delta.astype("f2").astype("f")
        rec["artifacts"][k] = export(OUT/k,quant,idx,v)
    if rec["artifacts"]["control"]!=ref["bundles"]["full"]:
        raise ValueError("control reproduction")
    return idx


def load(rec):
    idx = prepare(rec)
    original = Frozen()
    source = Tokenizer.from_file(str(PARENT/"tokenizer.json"))
    dest = np.asarray([original.tok.token_to_id(source.id_to_token(k)) for k in idx],dtype="i4")
    if len(np.unique(dest))!=len(idx):
        raise ValueError("mapping")
    init = load_file(PARENT/"model.safetensors")
    update = load_file((OUT/"control")/"model.safetensors")
    union = load_file(UNION/"model.safetensors")
    copied = {k:v.copy() for k,v in union.items()}
    rec["initial_differences"] = {}
    for key in union:
        left,right = union[key][dest],init[key][idx]
        np.testing.assert_array_equal(left[idx<30522],right[idx<30522])
        count = int((left!=right).reshape(len(idx),-1).any(1).sum())
        if count!={"weights":1676,"embeddings":118}[key]:
            raise ValueError("unexpected starting rows")
        rec["initial_differences"][key] = count
        copied[key][dest] = right
        union[key][dest] = update[key][idx]
    copy_path = OUT/"transfer"
    copy_path.mkdir()
    shutil.copyfile(UNION/"tokenizer.json",copy_path/"tokenizer.json")
    save_file(copied,str(copy_path/"model.safetensors"))
    rec["artifacts"]["transfer"] = digest(copy_path)
    copy_table = copied["embeddings"]*copied["weights"][:,None]
    del copied
    rec["remapped"] = int((idx!=dest).sum())
    path = OUT/"combination"
    path.mkdir(exist_ok=False)
    shutil.copyfile(UNION/"tokenizer.json",path/"tokenizer.json")
    save_file(union,str(path/"model.safetensors"))
    rec["artifacts"]["combination"] = digest(path)
    table = union["embeddings"]*union["weights"][:,None]
    enc = {k:TextEmbedding("Qdrant/constella-zero",specific_model_path=str(p.resolve()),local_files_only=True)
           for k,p in [("wp64_rules",PARENT)]+[(k,OUT/k) for k in rec["artifacts"]]}
    def encode(task,texts,z):
        _,rows,x,c,d,l = original.components(texts)
        result = dict(ends=original.finish(x,c,d,l),union_rules=norm(x+c))
        for k,fe in enc.items():
            v = np.stack(list(fe.query_embed(texts,batch_size=64)))
            result[k] = norm(v+c)
            if k in ("combination","transfer"):
                raw = compact_design(rows,len(table))@(table if k=="combination" else copy_table)
                np.testing.assert_allclose(norm(raw),v,atol=1.e-6)
                result["with_fallback" if k=="combination" else "transfer_fallback"] = original.finish(v,c,d,np.linalg.norm(raw,axis=1,keepdims=True))
        return result
    return encode


if __name__=="__main__":
    evaluate("u32",load,[(a,b) for a in ("first","second","control") for b in ("wp64_rules","v1")]+
             [("combination","union_rules"),("combination","v1"),("with_fallback","combination"),
              ("with_fallback","ends"),("with_fallback","v1"),("transfer","union_rules"),
              ("transfer_fallback","ends"),("with_fallback","transfer_fallback"),("combination","transfer")])
    with np.load("m24/u32.npz") as new:
        for tag,arms in [("u28",dict(control="full_rules",wp64_rules="wp64_rules")),
                         ("u30",dict(ends="ends",union_rules="union_rules"))]:
            with np.load("m24/"+tag+".npz") as ref:
                for task in TASKS:
                    for a,b in arms.items():
                        np.testing.assert_array_equal(new[task+"_"+a],ref[task+"_"+b])
