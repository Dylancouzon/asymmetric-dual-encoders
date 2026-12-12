"""Run from repository root. Never write into an input directory."""
from pathlib import Path
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time

import numpy as np
import onnxruntime as ort
import fastembed
from fastembed import TextEmbedding
from tokenizers import Tokenizer

ROOT = Path("work/m25")
BASE = ROOT / "nano"
NAME = "Qdrant/constella-nano"
REV = "ef9f8585f665b5a2eff02f2db773f1a233d98348"
OLD = "6bb167dc6f60d3992602235b8e8aaa374a309168"
HUB = Path.home()/".cache/huggingface/hub"
STELLA = "ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20"
CPU = "CPUExecutionProvider"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def norm(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError("invalid norm")
    return x / length


def package():
    api = read(ROOT/"hub.json")
    assert api["sha"] == REV
    src = HUB/"models--Qdrant--constella-nano/snapshots"/OLD
    BASE.mkdir(exist_ok=True)
    files = {}
    for row in api["siblings"]:
        name = row["rfilename"]
        if name in (".gitattributes", "README.md"):
            continue
        assert name in ("config.json","model.onnx","tokenizer.json","tokenizer_config.json",
                        "special_tokens_map.json","vocab.txt")
        p = BASE/name
        if not p.exists():
            shutil.copyfile(src/name, p)
        assert p.stat().st_size == row["size"]
        if name == "model.onnx":
            assert sha(p) == row["lfs"]["sha256"] == "9ba0acf57b71dc31bc5512c5445078a797fa51cf3e85587d6b8a506bfc55dbc2"
        else:
            assert hashlib.sha1(f"blob {row['size']}\0".encode()+p.read_bytes()).hexdigest() == row["blobId"]
        files[name] = sha(p)
    assert len(files) == 6
    return files


def model(path=BASE, provider=CPU):
    return TextEmbedding(NAME, specific_model_path=str(path.resolve()), local_files_only=True,
                         cache_dir=str((ROOT/"cache").resolve()), threads=4, providers=[provider])


def session(path=BASE):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.inter_op_num_threads = 1
    return ort.InferenceSession(str(path/"model.onnx"), sess_options=opt, providers=[CPU])


def raw(s, rows):
    width = max(map(len,rows))
    assert 2 <= width <= 512
    mask = np.arange(width)[None,:] < np.array(list(map(len,rows)))[:,None]
    ids = np.zeros(mask.shape, np.int64)
    ids[mask] = np.concatenate(rows)
    h = s.run(None, {"input_ids":ids, "attention_mask":mask.astype(np.int64)})[0]
    assert h.shape == (*ids.shape,1024)
    sums = (h*mask[:,:,None]).sum(1)
    ends = h[:,0]+h[np.arange(len(rows)),mask.sum(1)-1]
    return sums, ends


def parity():
    import onnx
    files = package()
    g = onnx.load(BASE/"model.onnx").graph
    m, s = model(), session()
    tok = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    texts = ["hello world", "", "résumé: 123", "one", "red backpack"] + [
        " ".join(["word"]*(k-2)) for k in (511,512,513,600)]
    lengths = [len(tok.encode(q).ids) for q in texts]
    assert lengths[-4:] == [511,512,513,600]
    tok.enable_truncation(max_length=512)
    rows = [tok.encode(q).ids for q in texts]
    ref = norm(raw(s, rows)[0])
    expected = [.00829927,-.00579543,-.05936033,.02826244,-.01873815]
    errors = {}
    for batch in [1,2,9]:
        x = np.stack(list(m.query_embed(texts,batch_size=batch)))
        assert x.dtype == np.float32 and x.shape == (len(rows),1024)
        np.testing.assert_allclose(x[0,:5],expected,atol=1e-6)
        err = float(abs(x-ref).max())
        cos = float((norm(x.astype(float))*norm(ref.astype(float))).sum(1).min())
        dev = float(abs(np.linalg.norm(x,axis=1)-1).max())
        assert err <= 1e-5 and cos >= .9999 and dev <= 1e-5
        errors[batch] = dict(error=err,cosine=cos,norm_error=dev)
    rec = dict(name=NAME, revision=REV, cached_revision=OLD, files=files,
               package_bytes=sum((BASE/k).stat().st_size for k in files),
               graph_initializers=sum(math.prod(t.dims) for t in g.initializer),
               source=sha(__file__), python=platform.python_version(), numpy=np.__version__,
               ort=ort.__version__, fastembed=fastembed.__version__, provider=s.get_providers(),
               family=type(m.model).__name__, dtype=str(x.dtype), prompt="", raw_lengths=lengths,
               served_lengths=list(map(len,rows)), pooling="masked mean, L2", batches=errors)
    print(rec,flush=True)
    save(ROOT/"baseline.json",rec)


def fit_inputs():
    # Restrict reads to the completed, committed U56 input manifest and its named shards.
    root = Path(os.environ["M24_INPUT"])/"natural"
    rec = read("m24/u56.json")["training"]
    job = rec["job"]
    probe = rec["probe"]
    assert read(root/"job.json") == job and sha(root/"job.json") == probe["job"]
    assert read(root/"probe.json") == probe and len(probe["parts"]) == 32
    assert job["rev"] == STELLA and job["n"] == 131072 and probe["agreement"] > .999
    assert job["data"] == sha(root/"questions.npz") == read("m24/d20.json")["questions"]
    teacher = HUB/"models--NovaSearch--stella_en_400M_v5/snapshots"/STELLA/"tokenizer.json"
    assert sha(teacher) == job["tokenizer"]
    assert Tokenizer.from_file(str(teacher)).get_vocab() == Tokenizer.from_file(str(BASE/"tokenizer.json")).get_vocab()
    with np.load(root/"questions.npz") as z:
        ids, ptr = z["ids"],z["ptr"]
    assert ptr[0] == 0 and ptr[-1] == len(ids) and len(ptr)==131073
    assert np.all(ids[ptr[:-1]]==101) and np.all(ids[ptr[1:]-1]==102)
    assert min(np.diff(ptr))>=3 and max(np.diff(ptr))<=512
    matrices = []
    for i,h in enumerate(probe["parts"]):
        p = root/f"quad{i}.npy"
        assert sha(p)==h and read(p.with_suffix(".json"))==[sha(root/"stamp.json"),h]
        a = np.load(p,mmap_mode="r")
        assert a.shape == (4096,1024) and a.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(a,axis=1),1,atol=1e-5)
        matrices.append(a)
    return ids,ptr,matrices


def train():
    import psutil
    start = time.monotonic()
    assert read(ROOT/"baseline.json")["files"] == package()
    ids,ptr,matrices = fit_inputs()
    s = session()
    for seed in (25,26,27):
        rng = np.random.default_rng(seed)
        idx = np.concatenate([rng.choice(65536,4096,replace=False)+offset for offset in (0,65536)])
        order = idx[np.argsort(np.diff(ptr)[idx],kind="stable")]
        result = []
        for j in range(0,len(order),512):
            if time.monotonic()-start > 600 or shutil.disk_usage(".").free < 8*2**30 or psutil.virtual_memory().available < 2*2**30:
                raise RuntimeError("resource stop")
            part = order[j:j+512]
            path = ROOT/f"fit-{seed}-{j}.npy"
            stamp = path.with_suffix(".json")
            key = [sha(__file__),sha("m24/u56.json"),digest(part.tolist()),sha(ROOT/"baseline.json")]
            if not stamp.exists():
                rows = [ids[ptr[i]:ptr[i+1]] for i in part]
                x = np.vstack([norm(raw(s,rows[k:k+32])[0]) for k in range(0,len(rows),32)])
                if j == 0:
                    np.testing.assert_allclose(x[:8],norm(raw(s,rows[:8])[0]),atol=1e-5)
                with path.open("xb") as f:
                    np.save(f,x)
                save(stamp,[key,sha(path)])
            assert read(stamp)==[key,sha(path)]
            result.append(np.load(path))
            print(seed,j+len(part),round(time.monotonic()-start,2),psutil.Process().memory_info().rss,flush=True)
            if os.getenv("SMOKE"):
                return
        x = np.vstack(result).astype(float)
        y = np.stack([matrices[i//4096][i%4096] for i in order]).astype(float)
        with (ROOT/f"fit{seed}.npz").open("xb") as f:
            np.savez(f,x=x,y=y,idx=order)


if __name__=="__main__":
    {"parity":parity,"train":train}[sys.argv[1]]()
