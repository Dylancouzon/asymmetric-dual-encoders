"""B2. Separate full-size document blocks with strict MLX arithmetic."""
import os
if os.environ.get("MLX_ENABLE_TF32")!="0":
    raise ValueError("require strict process")
import beir_mlx as pilot
from beir_mlx import b, ROOT, mx, np, time, json, fcntl, Path, hashlib


def run():
    start = time.monotonic()
    b.limits(ROOT,start)
    mx.set_cache_limit(2**30)
    mx.set_memory_limit(14*2**30)
    parent,torch,_ = b.load_teacher()
    import teacher
    tok,_ = teacher.load_teacher(dtype=torch.float32,device="mps")
    folder = Path(os.environ["HF_HOME"])/"hub/models--NovaSearch--stella_en_400M_v5/snapshots"/b.io.REV
    model = pilot.Stella(folder,mx.float32)
    def mlx32(seq):
        return pilot.encode(model,tok,seq)
    methods = {"mps":parent,"mlx32":mlx32}
    print(json.dumps(dict(script=b.io.sha(__file__),source=b.io.sha(pilot.__file__),torch=torch.__version__,
                          mlx=mx.__version__,tf32=os.environ["MLX_ENABLE_TF32"])),flush=True)
    for i,task in enumerate(pilot.TASKS):
        path = ROOT/task
        files = b.source_files(path,b.pinned_corpora()[task])
        stream = b.blocks(b.corpus_rows(files,1024),1024)
        _,first = next(stream)
        ids,texts = next(stream)
        shard = path/"parts/shard_00001024.npy"
        r = b.io.read(shard.with_suffix(".json"))
        if (r["sha256"]!=b.io.sha(shard) or r["texts"]!=b.digest(texts) or r["ids"]!=b.digest(ids)
            or r["start"]!=1024 or len(ids)!=1024):
            raise ValueError("shard")
        stored = np.load(shard)
        b.validate(stored,1024,np.float16,1e-3)
        if not i:
            for fn in methods.values():
                fn(first[:64])
        x = {}
        report = dict(task=task,shard=r["sha256"])
        for key in list(methods)[::1-2*i]:
            torch.mps.empty_cache()
            mx.clear_cache()
            b.limits(ROOT,start,torch)
            tick = time.monotonic()
            x[key] = methods[key](texts)
            elapsed = time.monotonic()-tick
            b.validate(x[key],1024,np.float32,1e-5)
            use = b.limits(ROOT,start,torch)
            if mx.get_peak_memory()/2**30+use["driver_gib"]+1>40:
                raise RuntimeError("memory")
            half = x[key].astype("f2")
            report[key] = dict(seconds=elapsed,rate=1024/elapsed,limits=use,sha=hashlib.sha256(x[key]).hexdigest(),
                               rows=int((half!=stored).any(1).sum()),coords=int((half!=stored).sum()),
                               byte_equal=half.tobytes()==stored.tobytes())
        a,c = (x[k].astype("f8") for k in ("mps","mlx32"))
        report["maxerr"] = float(np.abs(a-c).max())
        report["mincos"] = float(((a*c).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(c,axis=1))).min())
        print(json.dumps(report,allow_nan=False),flush=True)


if __name__=="__main__":
    with (ROOT/"worker.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
