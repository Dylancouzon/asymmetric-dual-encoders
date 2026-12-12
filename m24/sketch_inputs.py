"""U25. Keep development and excluded rows off the training worker."""
import json
import numpy as np
from role_inputs import OUT,training,compact
from prepare import sha

if __name__=="__main__":
    rows,y,info = training()
    tok,w = compact()
    with (OUT/"tokens.npz").open("xb") as f:
        np.savez(f,ptr=np.cumsum([0]+list(map(len,rows)),dtype="i4"),
                 ids=np.concatenate(rows).astype("i4"),weights=w)
    with (OUT/"sketch_source.json").open("x") as f:
        json.dump(dict(source=info,script=sha(__file__),tokens=sha(OUT/"tokens.npz")),f,indent=2)
    print("prepared",len(rows),len(y),flush=True)
