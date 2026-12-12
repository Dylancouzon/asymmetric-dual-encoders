"""G17. Drop the second direction for all additional words."""
from pathlib import Path
import sys
import numpy as np
import generalize as g
import public_eval as ev
from public_words import read,sha
from sign_rows import shrink,restore

ROOT = Path("m24")
TAG = "shared_row"


def load(rec):
    parent = g.frozen()
    a = parent.arrays
    rec.update(source=sha(__file__),g16=sha(ROOT/"sign_rows.json"))
    if read(ROOT/"sign_rows.json")["source"]!=sha(ROOT/"sign_rows.py"):
        raise ValueError("parent code")
    q,s = restore(*shrink(a["rest"],a["residual"]))
    arms = dict(full=parent,sign=g.variant(parent,rest=q,residual=s),
                single=g.variant(parent,residual=np.zeros_like(a["residual"]),alpha=np.ones_like(a["alpha"])))
    def encode(task,texts,_):
        return {k:np.stack([m.encode(s) for s in texts]) for k,m in arms.items()}
    return encode


if __name__=="__main__":
    if len(sys.argv)==1:
        ev.evaluate(TAG,load,[("single","full"),("single","sign"),("single","v1")])
    ev.verify(TAG)
    with np.load(ROOT/(TAG+".npz")) as cur,np.load(ROOT/"sign_rows.npz") as old:
        for t in ev.TASKS:
            for new,ref in (("full","full"),("sign","context")):
                np.testing.assert_array_equal(cur[t+"_"+new],old[t+"_"+ref])
    rec = read(ROOT/(TAG+".json"))
    mean,low,_ = rec["changes"]["single minus full"]
    d = [v["ndcg"]["single"]-v["ndcg"]["full"] for v in rec["tasks"].values()]
    print("single",mean>=-.001 and low>-.002 and min(d)>=-.002 and rec["changes"]["single minus v1"][0]>=.015,d)
