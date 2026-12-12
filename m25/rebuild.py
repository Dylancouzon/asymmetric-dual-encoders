"""Rebuild the private M6 package from the saved checkpoint and training counts."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from backbone import OUT,Nano
from nano import ROOT,read,sha,fit_inputs,digest
from replay import export
from export_idf import build


def main():
    expected=read("m25/m6_export.json")
    checkpoint=OUT/"I5-25.pt"
    reference=read("m25/idf.json")["inputs"]["seeds"]["25"]
    assert sha(checkpoint)==expected["checkpoint"]==read("m25/m6.json")["inputs"]["records"]["25"]["checkpoint"]
    assert sha("m25/export_idf.py")==expected["pool"] and sha("m25/replay.py")==expected["writer"]
    assert sha(OUT/"bank-25.npz")==reference["bank"]
    ids,ptr,_=fit_inputs()
    counts=np.zeros(30522,dtype=np.int64)
    with np.load(OUT/"bank-25.npz") as bank:
        selected=bank["ix"]
    assert len(set(selected))==len(selected)==8192
    for i in selected:
        counts[np.unique(ids[ptr[i]:ptr[i+1]])]+=1
    assert digest(counts.tolist())==reference["count"]
    weight=1+np.log((len(selected)+1)/(counts+1))
    table=np.sqrt(weight/np.median(weight)).astype(np.float32)
    table[[101,102]]=1
    net=Nano().eval()
    net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    with tempfile.TemporaryDirectory(dir=OUT) as name:
        tmp=Path(name)
        control=export(net,tmp/"control")
        assert control==expected["control"]
        report=build(tmp/"M6",table,tmp/"control")
        assert all(expected[k]==v for k,v in report.items())
        for key,h in report["files"].items():
            assert sha(ROOT/"M6"/key)==h
    print("Matched all six files",report["bytes"],report["files"]["model.onnx"])


if __name__=="__main__":
    main()
