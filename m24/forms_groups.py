"""U51 reuses U43's balanced sampler and checkpointed worker with a fixed new job."""
from pathlib import Path
import sys
import time
import numpy as np
import quad
from quad import groups,checksum,add,versions,read,save,sha,TABLE

OUT = TABLE.parent/"forms_groups"
SEEDS = (20261230,20261231)
PASSES = 16
NEW = 252317
PREVIOUS = 283887
N = NEW+PREVIOUS
codes = quad.scripts


def scripts(root):
    return dict(codes(root),**{"forms_groups.py":sha(root/"forms_groups.py")})


def configure():
    quad.SEEDS,quad.REPS,quad.scripts = SEEDS,PASSES,scripts


def prepare():
    from public_encoder import weights
    from forms import inputs,OUT as FORMS
    from public_words import inventory
    quad.smoke()
    job,pt,ii,cat = inputs()
    idx,_,_,_ = inventory()
    previous = read(quad.OUT/"models.json")["job"]
    fit = read(FORMS/"fit.json")
    if (len(idx)-1!=PREVIOUS or sum(cat<3)!=NEW or fit["model"]!=sha(FORMS/"extra.safetensors")
        or fit["job"]!=job or previous["table"]!=sha(TABLE/"table.json")
        or read(TABLE/"table.json")["table"]!=sha(TABLE/"plain.safetensors")
        or previous["data"]!=sha(quad.OUT/"quad_inputs.npz") or N%4):
        raise ValueError("source")
    with np.load(quad.OUT/"quad_inputs.npz") as f:
        np.testing.assert_array_equal(idx,f["idx"])
        p = f["ptr"][:PREVIOUS+1]
        ids = np.r_[f["ids"][:p[-1]],ii[:pt[NEW]]]
        ptr = np.r_[p,p[-1]+pt[1:NEW+1]]
    OUT.mkdir(exist_ok=False)
    t = time.monotonic()
    w = np.empty((N,1024),"f")
    base = weights(TABLE/"plain.safetensors")
    bias = base[101]+base[102]
    w[:PREVIOUS] = base[idx[:-1]]
    del base
    w[PREVIOUS:] = weights(FORMS/"extra.safetensors")[:NEW]
    raw,orders,lengths = [],[],[]
    r = np.empty((N//4,1024),"f")
    # Only the new suffix of the population is ever updated.
    for h,j,a,order,sizes in quad.bundles(N):
        if j==0:
            total = np.zeros((NEW,1024),"f")
        for i in range(0,len(r),4096):
            r[i:i+4096] = w[a[i:i+4096]].sum(1)+bias
        lengths.append(np.linalg.norm(r,axis=1))
        orders.append(checksum(order))
        center = r.mean(0,dtype="d").astype("f")
        which = np.flatnonzero(order>=PREVIOUS)
        for i in range(0,NEW,4096):
            part = which[i:i+4096]
            total[order[part]-PREVIOUS] += r[part//4]-center
        if j<2 or j%4==3:
            print(h,"prepared",j+1,time.monotonic()-t,flush=True)
        if j==PASSES-1:
            path = OUT/f"raw{h}.npy"
            total /= PASSES
            with path.open("xb") as f:
                np.save(f,total)
            raw.append(sha(path))
        if time.monotonic()-t>720:
            raise ValueError("budget")
    p = OUT/"quad_inputs.npz"
    with p.open("xb") as f:
        np.savez_compressed(f,ids=ids,ptr=ptr,lengths=np.stack(lengths))
    save(OUT/"quad_job.json",dict(n=N,seeds=SEEDS,reps=PASSES,orders=orders,raw=raw,data=sha(p),
         scripts=scripts(Path("m24")),teacher=versions(),parent=sha(FORMS/"fit.json"),
         encoder=sha("m24/public_encoder.py"),numpy=np.__version__))


def extract():
    m = read(Path("quad_receipt.json"))
    if m["job"]!=sha("quad_job.json") or read(Path("quad_job.json"))["scripts"]!=scripts(Path(".")):
        raise ValueError("job")
    parts = []
    for h in range(2):
        p = Path(f"quad_out{h}.npy")
        if sha(p)!=m["out"][h]:
            raise ValueError("output")
        q = Path(f"forms_out{h}.npy")
        a = np.load(p,mmap_mode="r")[PREVIOUS:]
        if not q.exists():
            with q.open("xb") as f:
                np.save(f,a)
        np.testing.assert_array_equal(np.load(q,mmap_mode="r"),a)
        parts.append(sha(q))
    save(Path("forms_receipt.json"),dict(source=sha("quad_receipt.json"),out=parts))
    print(parts,flush=True)


if __name__=="__main__":
    configure()
    {"prepare":prepare,"worker":quad.worker,"extract":extract,"check":quad.smoke}[sys.argv[1]]()
