"""Independent dual test via the adjoint system and Cholesky, with double precision products."""
import json
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from probe_scores import evaluate
from studio_input import PACK
from universal import sha


def load(rec):
    rec["worker"] = job = json.loads((PACK/"run.json").read_text())
    info = json.loads((PACK/"local.json").read_text())
    rec["check"] = sha(__file__)
    if (job["script"]!=sha("m24/kernels.py") or job["output"]!=sha(PACK/"output.npz")
        or job["inputs"]!=sha(PACK/"inputs.npz") or job["inputs"]!=info["data"]
        or info["script"]!=sha("m24/studio_input.py") or info["inputs"]!=rec["training"]
        or json.load(open("m24/u9.json"))["fits"]["linear"]["ridge"]!=job["penalty"]):
        raise ValueError("provenance")
    with np.load(PACK/"inputs.npz") as f,np.load(PACK/"output.npz") as results:
        q,z,t = [f[k].astype("d") for k in ("q","z","t")]
        lin,poly = results["linear"],results["poly"]
    y = t-z
    b = cho_solve(cho_factor(z.T@z+16*np.eye(1024)),z.T@y)
    rec["linear_error"] = float(np.max(np.abs(q@b-lin)))
    np.testing.assert_allclose(q@b,lin,atol=2.e-6)
    print("linear",rec["linear_error"],flush=True)
    samples = np.linspace(0,len(q)-1,16,dtype=int)
    gram = (z@z.T).T
    gram += 1.
    np.square(gram,out=gram)
    gram.flat[::len(z)+1] += 16
    factors = cho_factor(gram,overwrite_a=True)
    cross = np.square(1+z@q[samples].T)
    check = cho_solve(factors,cross).T@y
    rec["adjoint_error"] = float(np.abs(check-poly[samples]).max())
    np.testing.assert_allclose(check,poly[samples],atol=2.e-6)
    print("dual",rec["adjoint_error"],flush=True)
    from directions import norm
    offset = 0
    def encode(task,texts,v):
        nonlocal offset
        sl = slice(offset,offset+len(v))
        offset = sl.stop
        np.testing.assert_array_equal(q[sl],v)
        return dict(linear=norm(v+lin[sl]),poly=norm(v+poly[sl]))
    return encode


if __name__=="__main__":
    evaluate("u12",load,[(a,b) for a in ("linear","poly") for b in ("v1","u7")]+[("poly","linear")])
