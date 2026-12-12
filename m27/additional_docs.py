"""Encode private editorial answer text with the offline pinned MPS loader."""
from pathlib import Path
import os,sys,json,time
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",M7_ENCODER="stella-400M-v5",
                  M7_DEVICE="mps",HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
from additional_data import digest, ROOT
import numpy as np
import torch
from huggingface_hub import hf_hub_download

def encode(site):
    begin = time.monotonic()
    pins = json.loads(Path("m24/transfer_pins.json").read_text())
    for name,h in pins["code"].items():
        assert digest(Path("m7src")/name)==h
    import teacher as t
    assert t.TEACHER_REV=="ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20"
    assert t.DEVICE=="mps" and not t.DOC_PREFIX and t.SPEC.pooling=="mean" and t.SPEC.post_dense=="2_Dense_1024"
    for name,h in pins["encoder"].items():
        path = hf_hub_download(t.TEACHER,name,revision=t.TEACHER_REV,local_files_only=True,token=False)
        assert digest(Path(path))==h, name
    inp = ROOT/(site+".json")
    data = json.loads(inp.read_text())
    assert 80<=len(data)<=200 and len(set(d["topic"] for d in data))>=8
    texts = [d["a"] for d in data]
    for n in (4,16,len(data)):
        x = t.encode(texts[:n],prefix="",max_length=512,batch_tokens=4096,dtype=torch.float16)
        assert x.shape==(n,1024) and x.dtype==np.float32
        np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=1e-5)
        m = torch.mps.driver_allocated_memory()
        print(site,n,time.monotonic()-begin,m)
        assert m<11*2**30
        if n==4:
            first=x
        else:
            assert np.min(np.sum(first*x[:4],axis=1))>.999
    out = ROOT/(site+".npy")
    with out.open("xb") as f:
        np.save(f,x)
    stamp = dict(inputs=digest(inp),vectors=digest(out),script=digest(Path(__file__)),
                 processing=digest(Path("m27/additional_data.py")),pins=digest(Path("m24/transfer_pins.json")),
                 torch=torch.__version__,seconds=time.monotonic()-begin)
    (ROOT/(site+".stamp")).write_text(json.dumps(stamp))

if __name__=="__main__":
    encode(sys.argv[1])
