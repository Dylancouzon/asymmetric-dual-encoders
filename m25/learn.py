"""Small continued-learning experiments. Development predictions are never training inputs."""
import sys
import random
import re
import time
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from backbone import OUT,Nano,tensors,split,guard
from nano import ROOT,BASE,read,save,digest,sha
import screen
from development import TASKS,data

TOK=Tokenizer.from_file(str(BASE/"tokenizer.json"))
TOK.no_padding()
TOK.enable_truncation(max_length=512)
DEV="mps"


def edit(row,kind,rng):
    row=list(map(int,row))
    if kind=="plain":
        return row
    if kind=="mask":
        j=rng.randrange(1,len(row)-1)
        row[j]=103
        return row
    if kind=="mix":
        kind=rng.choice(["char","split","prefix"])
    text=TOK.decode(row)
    if TOK.encode(text).ids!=row:
        return row
    if kind=="prefix":
        out=rng.choice(["look up ","i need information about ","show me "])+text
    elif kind=="brief":
        out=re.sub(r"\b(?:the|a|an|of|in|is|are|to|on|for)\b|[?!.;,]"," ",text)
    else:
        spans=list(re.finditer(r"\b[a-z]{5,}\b",text))
        if not spans:
            return row
        w=rng.choice(spans)
        j=rng.randrange(w.start()+1,w.end()-1)
        if kind=="sub":
            out=text[:j]+rng.choice("abcdefghijklmnopqrstuvwxyz".replace(text[j],""))+text[j+1:]
        elif kind=="char":
            out=text[:j]+rng.choice(["",text[j]*2])+text[j+1:]
        else:
            assert kind=="split"
            out=text[:j]+" "+text[j:]
    new=TOK.encode(out).ids
    return new if 2<len(new)<512 else row


def batches(arm,seed):
    rows,y,idx=split()
    rng=np.random.default_rng(seed)
    sel=rng.permutation(np.r_[rng.choice(8192,4096,replace=False),8192+rng.choice(8192,4096,replace=False)])
    r=random.Random(seed)
    kind={"C4":"char","C5":"split","C6":"mask","C7":"mix"}.get(arm,"plain")
    sample=[edit(rows[i],kind if r.random()<.5 else "plain",r) for i in sel]
    meta=dict(rows=digest(idx[sel].tolist()),augmented=digest(sample),changed=sum(x!=rows[i].tolist() for x,i in zip(sample,sel,strict=True)))
    return sample,y[sel],meta


def build(arm):
    net=Nano().to(DEV)
    if arm in ("C1","C2"):
        net.requires_grad_(False)
        if arm=="C1":
            net.head.requires_grad_(True)
        else:
            # Require the input gradient even when embeddings are frozen. See gradcheck.py.
            net.ln.register_forward_pre_hook(lambda m,x:(x[0].requires_grad_(True),))
            for m in net.modules():
                if isinstance(m,torch.nn.LayerNorm):
                    m.requires_grad_(True)
    learn=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(learn,lr={"C1":3e-5,"C2":1e-4}.get(arm,3e-6),weight_decay=0.,foreach=False)
    return net,learn,opt


def step(net,learn,opt,rows,targets):
    opt.zero_grad(set_to_none=True)
    q=net(*tensors(rows,DEV))
    loss=1-(q*torch.as_tensor(targets,device=DEV)).sum(1).mean()
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(learn,1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return [loss.item(),grad.item()]


@torch.no_grad()
def predict(net,rows):
    return np.vstack([net(*tensors(rows[i:i+32],DEV)).cpu().numpy() for i in range(0,len(rows),32)])


def smoke():
    t=time.monotonic()
    rows,y,_=batches("C7",25)
    n,p,o=build("C7")
    for k in (32,64):
        print(k,step(n,p,o,rows[:k],y[:k]),guard(t),flush=True)
    f=OUT/"smoke.pt"
    with f.open("xb") as h:
        torch.save((n.state_dict(),o.state_dict()),h)
    a=step(n,p,o,rows[64:128],y[64:128])
    ref=predict(n,rows[:32])
    del n,p,o
    n,p,o=build("C7")
    w,s=torch.load(f,map_location="cpu",weights_only=True)
    n.load_state_dict(w)
    o.load_state_dict(s)
    b=step(n,p,o,rows[64:128],y[64:128])
    diff=float(abs(ref-predict(n,rows[:32])).max())
    print(a,b,diff,guard(t))
    assert diff<1e-5
    f.unlink()


def diagnostic():
    rows,y,idx=split()
    sel=np.r_[16384:16896,18432:18944]
    views={}
    for kind in ["plain","sub","brief"]:
        rng=random.Random(251214)
        views[kind]=[edit(rows[i],kind,rng) for i in sel]
    return views,y[sel],digest(idx[sel].tolist())


def diagnostic_scores(n,views,y):
    out={}
    for name,rows in views.items():
        q=predict(n,rows)
        cos=(q*y).sum(1)
        changed=np.array([a!=b for a,b in zip(views["plain"],rows,strict=True)])
        out[name]=[dict(cosine=float(cos[s].mean()),changed=int(changed[s].sum())) for s in (slice(512),slice(512,None))]
    return out


def run(arm,seed):
    from stage import authorize
    authorize(arm,seed)
    t=time.monotonic()
    assert arm in [f"C{i}" for i in range(1,8)]
    assert sha("m25/backbone.py")==read(OUT/"parity.json")["source"]
    check=read(OUT/"gradcheck.json")
    assert check["graph"]==sha("m25/backbone.py") and check["source"]==sha("m25/gradcheck.py")
    assert {(c["mode"],c["n"]) for c in check["cases"] if c["relative"]<1e-3}>={(k,n) for k in ("ln_input","full") for n in (8,64)}
    assert sha(BASE/"tokenizer.json")==read("m25/baseline.json")["files"]["tokenizer.json"]
    torch.manual_seed(seed)
    rows,y,meta=batches(arm,seed)
    n,p,o=build(arm)
    views,held,ix=diagnostic()
    meta.update(source=sha(__file__),gradcheck=sha(OUT/"gradcheck.json"),arm=arm,seed=seed,diagnostic_ids=ix,base=diagnostic_scores(n,views,held),
                trainable=sum(z.numel() for z in p),steps=[],views=digest(views),parity=sha(OUT/"parity.json"))
    for j in range(0,len(rows),64):
        pair=step(n,p,o,rows[j:j+64],y[j:j+64])
        stats=guard(t)
        if j%1024==0 or j+64==len(rows):
            meta["steps"].append([j+64,pair,stats])
            print(arm,seed,meta["changed"],meta["steps"][-1],flush=True)
    n.eval()
    meta["post"]=diagnostic_scores(n,views,held)
    print("cosine change",[[round(a["cosine"]-b["cosine"],7) for a,b in zip(meta["post"][k],meta["base"][k])] for k in views])
    output={}
    meta["queries"]={}
    for task in TASKS:
        _,texts,_,_=data(task)
        output[task]=predict(n,[e.ids for e in TOK.encode_batch(texts)])
        meta["queries"][task]=digest(texts)
    path=OUT/f"{arm}-{seed}.npz"
    with path.open("xb") as f:
        np.savez(f,**output)
    meta.update(predictions=sha(path),resources=guard(t),weights=hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in n.parameters())).hexdigest())
    save(path.with_suffix(".json"),meta)


def evaluate(tag,arms,seeds):
    assert seeds in ([25],[25,26,27]) and len(set(arms))==len(arms)
    from stage import authorize
    state={}
    records={}
    for arm in arms:
        for seed in seeds:
            authorize(arm,seed)
            path=OUT/f"{arm}-{seed}.npz"
            r=read(path.with_suffix(".json"))
            assert r["predictions"]==sha(path) and (r["arm"],r["seed"])==(arm,seed)
            state[arm,seed]=(path,r)
            records[path.stem]=r
    def generate(z,state,texts):
        for (name,seed),(path,r) in state.items():
            task,=[k for k,v in r["queries"].items() if v==digest(texts)]
            with np.load(path) as h:
                yield name,seed,h[task]
    screen.evaluate(tag,dict(source=sha(__file__),records=records),state,generate)


if __name__=="__main__":
    mode,*args=sys.argv[1:]
    if mode=="smoke":
        smoke()
    elif mode=="score":
        evaluate(args[0],args[2:],list(map(int,args[1].split(","))))
    else:
        assert mode=="train"
        for arm in args[1:]:
            for seed in map(int,args[0].split(",")):
                run(arm,seed)
