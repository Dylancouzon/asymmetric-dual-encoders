"""Compare mixed-length gradient paths to CPU before relying on MPS fits."""
import torch
from learn import batches
from backbone import OUT,Nano,tensors
from nano import sha,save


def gradients(rows,target,device,mode):
    n=Nano().to(device)
    if mode.startswith("ln"):
        n.requires_grad_(False)
        if mode=="ln_input":
            n.ln.register_forward_pre_hook(lambda m,x:(x[0].requires_grad_(True),))
        for m in n.modules():
            if isinstance(m,torch.nn.LayerNorm):
                m.requires_grad_(True)
    q=n(*tensors(rows,device))
    loss=1-(q*torch.as_tensor(target,device=device)).sum(1).mean()
    loss.backward()
    return {k:v.grad.cpu().flatten() for k,v in n.named_parameters() if v.requires_grad}


if __name__=="__main__":
    rows,y,_=batches("C3",25)
    rec=dict(source=sha(__file__),graph=sha("m25/backbone.py"),cases=[])
    for mode in ("ln","ln_input","full"):
        for k in (8,64):
            a=gradients(rows[:k],y[:k],"cpu",mode)
            b=gradients(rows[:k],y[:k],"mps",mode)
            delta={key:(a[key]-b[key]).norm().item() for key in a}
            u,v=[torch.cat(list(x.values())).double() for x in (a,b)]
            stats=dict(mode=mode,n=k,cpu=u.norm().item(),mps=v.norm().item(),
                       cosine=torch.cosine_similarity(u,v,dim=0).item(),
                       relative=((u-v).norm()/u.norm()).item(),max_layer=max(delta,key=delta.get))
            print(stats,flush=True)
            rec["cases"].append(stats)
            del a,b,u,v
    save(OUT/"gradcheck.json",rec)
