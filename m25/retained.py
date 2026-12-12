"""E5. Save an independent private checkpoint before assessing its export."""
import time
import hashlib
import torch
from replay import export,check
from backbone import OUT,guard,Nano
from nano import ROOT,sha,save
from learn import batches,build,step


def fingerprint(net):
    return hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters())).hexdigest()


if __name__=="__main__":
    t=time.monotonic()
    torch.manual_seed(28)
    rows,y,r=batches("C4",28)
    n,p,o=build("C4")
    for i in range(0,len(rows),64):
        val=step(n,p,o,rows[i:i+64],y[i:i+64])
        if i%1024==0:
            print(i+64,val,guard(t))
    f=OUT/"C4-28.pt"
    h=fingerprint(n)
    with f.open("xb") as fp:
        torch.save(n.cpu().state_dict(),fp)
    del n,p,o
    net=Nano().eval()
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    assert h==fingerprint(net)
    path=ROOT/"C4"
    rec=export(net,path)
    rec.update(arm="C4",seed=28,weights=h,training=r,source=sha(__file__),helpers=sha("m25/learn.py"),
               checkpoint=sha(f),exporter=sha("m25/replay.py"),parity=check(net,path))
    save(OUT/"export.json",rec)
