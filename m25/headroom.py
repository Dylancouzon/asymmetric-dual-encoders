"""Development-only teacher reference. Do not make training outputs."""
from pathlib import Path
import os
import hashlib
import numpy as np
from nano import sha,read,STELLA,norm
import screen
from development import prepare,TASKS


def reference(z,state,texts):
    task=TASKS[state.pop(0)]
    root=Path(os.environ["M24_INPUT"])/("query_"+task)
    r=read(root/"meta.json")
    assert r==read("m24/teacher_check.json")["tasks"][task]["inputs"]
    assert r["revision"]==STELLA and r["script"]==sha("m24/teacher_check.py")
    assert r["teacher"]==sha("m7src/teacher.py") and r["prefix"]==read("m24/u56.json")["training"]["job"]["prefix"]
    _,qs,ids,_,_=prepare.dataset(task)
    assert len(qs)==r["n_docs"]
    assert hashlib.sha256(b"".join(t.encode()+b"\0" for t in qs)).hexdigest()==r["query_order"]
    order=sorted(range(len(qs)),key=lambda i:hashlib.sha256(ids[i].encode()).digest())[:1024]
    assert texts==[qs[i] for i in order]
    assert sha(root/"vectors.npy")==r["sha256"]
    q=np.load(root/"vectors.npy")[order]
    assert q.shape==(1024,1024) and q.dtype==np.float32
    np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-5)
    yield "Stella",0,q
    yield "half",0,norm(q.astype(float)+z["x"])


if __name__=="__main__":
    screen.evaluate("headroom",dict(source=sha(__file__),teacher=sha("m24/teacher_check.json")),[0,1],reference)
