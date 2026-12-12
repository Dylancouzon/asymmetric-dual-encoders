"""D19. Frozen model parity through the local FastEmbed API. Development only."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import tempfile
import time
import numpy as np
from fastembed.common import safetensors_utils
from fastembed.text import static_embedding,text_embedding
from fastzero import TextEmbedding,LocalTextEmbedding,TermZero,NAME,DEFAULT,MODEL,LIBRARY
from public_words import sha,read,save,BASE,MODELS,tokenizer
from screen import load_task,TASKS

FILE = Path("m24/d19.json")
REF = "0d8b1f7acf732d6c79c30c0db51fde720dae232654ee9959c75e564427ee7703"


def sources():
    return {str(k):sha("m24/"+k+".py") for k in ("fastzero","fastzero_pack","fastzero_test","term_native",
            "native_public","public_words","screen","prepare","forums")} | {
            m.__name__:sha(m.__file__) for m in (safetensors_utils,static_embedding,text_embedding)}


def checked():
    if sha("m24/u57.json")!=REF:
        raise ValueError("U57 receipt")
    ref = read(Path("m24/u57.json"))
    rec = read(DEFAULT/"conversion.json")
    if (ref["fastembed"]!=sha(static_embedding.__file__) or rec["u57"]!=REF or ref["v1"]!=MODELS or
        rec["source"]!=sha("m24/fastzero_pack.py") or rec["library"]!=LIBRARY or rec["model"]!=MODEL
        or rec["tokenizer"]!=MODELS["tokenizer.json"] or ref["build"]["library"]!=LIBRARY
        or any(sha("m24/"+k)!=v for k,v in ref["build"]["scripts"].items())):
        raise ValueError("provenance")
    tokenizer()
    return rec


def control(mapped):
    obj = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(BASE),local_files_only=True,mmap=mapped)
    if isinstance(obj.model.embeddings,np.memmap)!=mapped:
        raise ValueError("v1 mapping")
    return obj


def reject(call):
    try:
        call()
    except (ValueError,TypeError):
        return
    raise AssertionError("invalid call accepted")


def check():
    start = time.monotonic()
    meta = dict(conversion=checked(),scripts=sources(),tasks={})
    if any(item["model"]==NAME for item in TextEmbedding.list_supported_models()):
        raise ValueError("registry collision")
    ref = TermZero("terms2")
    original,mapped = control(False),control(True)
    obj = LocalTextEmbedding(lazy_load=True)
    if obj.embedding_size!=1024 or obj.model._native is not None:
        raise ValueError("constructor")
    extra = ["","   ","[SEP] [CLS]","qzzqxxz qzzqxxz","東京 你好","x "*601,"a1 🤔 11th","Été\nÉté",
             "a"*300,"how many cm in one inch?","x\0 "]
    extra += [" ".join("token"+str(i) for i in range(n)) for n in (1,2,31,32,33,70,300)]
    def single(s):
        return next(obj.query_embed(s))
    with ThreadPoolExecutor(4) as pool:
        for s,v in zip(extra,pool.map(single,extra),strict=True):
            np.testing.assert_array_equal(v,ref.encode(s))
    obj.warmup()
    if list(obj.query_embed([])) or obj.token_count(extra)!=sum(len(ref.tok.encode(s).ids) for s in extra):
        raise ValueError("iterator")
    reject(lambda:list(obj.passage_embed(["example"])))
    reject(lambda:list(obj.embed(["example"])))
    reject(lambda:list(obj.query_embed(["example"],parallel=2)))
    reject(lambda:list(obj.query_embed([None])))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for k in ("model.safetensors","tokenizer.json"):
            (root/k).write_bytes(b"bad")
        reject(lambda:LocalTextEmbedding(specific_model_path=root))
        (root/"tokenizer.json").write_bytes((DEFAULT/"tokenizer.json").read_bytes())
        reject(lambda:LocalTextEmbedding(specific_model_path=root))
    meta.update(fixtures=len(extra))
    for task in TASKS:
        _,q,ids,_,stats = load_task(task)
        part = "source" if task in ("squad","esci") else "forums"
        path = Path(f"m24/u1_{part}.json")
        if sha(path)!=read(Path("m24/u57.json"))["tasks"][task]["ref"] or stats!=read(path)["tasks"][task]["inputs"]:
            raise ValueError("task")
        y = np.stack([ref.encode(s) for s in q])
        z = np.stack(list(obj.query_embed(iter(q),batch_size=64)))
        np.testing.assert_array_equal(y.view("u4"),z.view("u4"))
        with ThreadPoolExecutor(4) as pool:
            m = np.stack(list(pool.map(single,q)))
        np.testing.assert_array_equal(y.view("u4"),m.view("u4"))
        v,u = [np.stack(list(a.query_embed(q,batch_size=64))) for a in (original,mapped)]
        np.testing.assert_array_equal(v.view("u4"),u.view("u4"))
        meta["tasks"][task] = dict(n=len(ids),reference=sha(path),native=hashlib.sha256(y).hexdigest(),
                                    control=hashlib.sha256(v).hexdigest())
        print(task,len(ids),time.monotonic()-start,flush=True)
    if sum(t["n"] for t in meta["tasks"].values())!=13509 or time.monotonic()-start>720:
        raise ValueError("coverage or cap")
    save(FILE,dict(meta,seconds=time.monotonic()-start))


if __name__=="__main__":
    check()
