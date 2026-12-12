"""U37. Local teacher inference on numeric Wikipedia word sequences."""
import json
import time
import numpy as np
from prepare import ROOT,REV,sha
from dict_worker import teacher

OUT = ROOT/"titles"


def collect():
    m = json.loads((OUT/"titles.json").read_text())
    if (m["data"]!=sha(OUT/"title_ids.npz") or m["teacher"]!=sha("m7src/teacher.py")
        or m["script"]!=sha("m24/title_input.py") or m["helper"]!=sha("m24/dict_worker.py")
        or m["rev"]!=REV):
        raise ValueError("source")
    with np.load(OUT/"title_ids.npz") as f:
        ids,ptr = f["ids"],f["ptr"]
    if (len(ptr)!=m["n"]+1 or ptr[0]!=0 or ptr[-1]!=len(ids) or np.diff(ptr).min()<2
        or np.diff(ptr).max()>32 or ids.min()<999 or ids.max()>=30522):
        raise ValueError("range")
    rows = [ids[i:j].tolist() for i,j in zip(ptr,ptr[1:])]
    order = np.argsort(np.diff(ptr),kind="stable")
    encode,t,torch = teacher()
    if t.TEACHER_REV!=REV or t.DEVICE!="mps" or t.SPEC.pooling!="mean":
        raise ValueError("teacher")
    rec = dict(source=sha(OUT/"titles.json"),script=sha(__file__),prefix=t.QUERY_PREFIX,torch=torch.__version__,shards=[])
    start = time.monotonic()
    def guard(step):
        mem = torch.mps.driver_allocated_memory()
        elapsed = time.monotonic()-start
        print(step,elapsed,mem,flush=True)
        if mem>11*2**30 or elapsed>1200:
            raise ValueError("resources")
    small = encode(rows[:32])
    guard(32)
    large = encode(rows[:512])
    guard(512)
    rec["agreement"] = float((small*large[:32]).sum(1).min())
    if rec["agreement"]<.999:
        raise ValueError("batch")
    all_rows = np.empty((len(rows),1024),"f")
    for i in range(0,len(rows),8192):
        p = OUT/f"block{i}.npy"
        stamp = p.with_suffix(".json")
        ix = order[i:i+8192]
        if not stamp.exists():
            with p.open("xb") as f:
                np.save(f,encode([rows[k] for k in ix]))
            stamp.write_text(json.dumps([rec["source"],rec["script"],sha(p)]))
        if json.loads(stamp.read_text())!=[rec["source"],rec["script"],sha(p)]:
            raise ValueError("resume")
        all_rows[ix] = np.load(p)
        rec["shards"].append(sha(p))
        guard(i+len(ix))
    np.testing.assert_allclose(np.linalg.norm(all_rows,axis=1),1,atol=1.e-5)
    rec["aligned"] = float((all_rows[:512]*large).sum(1).min())
    if rec["aligned"]<.999:
        raise ValueError("alignment")
    with (OUT/"title_y.npy").open("xb") as f:
        np.save(f,all_rows)
    rec.update(sha=sha(OUT/"title_y.npy"),seconds=time.monotonic()-start)
    with (OUT/"teacher.json").open("x") as f:
        json.dump(rec,f,indent=2)


if __name__=="__main__":
    collect()
