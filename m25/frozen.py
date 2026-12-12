"""Private M6. Preserve the original fit and its matched lookup weights."""
import sys
import time
import torch
import numpy as np
from m6 import inputs, Nano, ROOT, OUT, read, sha, guard, save
from replay import export
from export_idf import build, verify


def main(smoke):
    start=time.monotonic()
    info=inputs()
    rec=read("m25/m6.json")
    decision=read("m25/m6_decision.json")
    assert decision["input"]==sha("m25/m6.json") and decision["results"]["repeat"]
    assert rec["inputs"]["records"]["25"]==info["records"][25]
    assert rec["inputs"]["idf"]==info["idf"]
    net=Nano().eval()
    net.load_state_dict(torch.load(OUT/"I5-25.pt",weights_only=True,map_location="cpu"))
    name="M6-smoke" if smoke else "M6"
    source=OUT/(name+"-control")
    control=export(net,source)
    table=np.load(OUT/"idf-25.npy")
    r=build(ROOT/name,table,source)
    print(name,r["bytes"],guard(start))
    r.update(source=sha(__file__),writer=sha("m25/replay.py"),pool=sha("m25/export_idf.py"),
             checkpoint=info["records"][25]["checkpoint"],control=control,table=sha(OUT/"idf-25.npy"),
             checks=verify(ROOT/name,table,smoke,source,"m6","M6"))
    print(guard(start))
    save(OUT/("m6-smoke.json" if smoke else "m6_export.json"),r)


if __name__=="__main__":
    assert sys.argv[1] in ("smoke","full")
    main(sys.argv[1]=="smoke")
