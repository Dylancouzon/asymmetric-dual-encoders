"""M15.1 follow-up (exploratory, post hoc): does E26's serve-time query centering help the released
Zero v1 table, which was trained, not ridge-fitted, on Stella's index? Reuses the caches of
`m15_1_isotropy.py one stella-400M-v5`.

    M7_ENCODER=stella-400M-v5 m15_1_released.py   -> results/m15_1_released_zero.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in ("m15src", "m8src", "m7src"):
    sys.path.insert(0, str(REPO / p))
import m15_1_isotropy as M  # noqa: E402

ZERO_REPO = "DylanCouzon/zero-query-encoder-v1"
RESULT = REPO / "results" / "m15_1_released_zero.json"


def main():
    import functools
    import teacher
    from huggingface_hub import snapshot_download
    teacher.encode_cached = functools.partial(teacher.encode_cached, batch_tokens=8192)
    import e8_towers as E8
    from common import load_public
    E8.fit_list = lambda: json.loads(M.FIT.read_text())
    t = E8.Tower("stella-400M-v5")
    mu = M.unit(t.Y).mean(0)
    snap = Path(snapshot_download(ZERO_REPO))
    sys.path.insert(0, str(snap))
    from zero_encoder import ZeroQueryEncoder
    zero = ZeroQueryEncoder(snap, variant="int8")
    rec = {"model": ZERO_REPO, "snapshot": snap.name, "variant": "int8", "sets": {}}
    for ds in M.SETS:
        data = load_public(ds)
        D = M.unit(t.docs(f"e8-six-{ds}-docs", data["doc_texts"]))
        Q = M.unit(t.ceiling_queries(f"e8-six-{ds}-q", data["q_texts"]))
        Z = M.unit(zero.encode(data["q_texts"]))
        variants = {"teacher": Q, "zero": Z, "zero_qcenter": M.unit(Z - mu)}
        perq = {v: t.score(q, data["q_ids"], D, data["doc_ids"], data["qrels"]) for v, q in variants.items()}
        rec["sets"][ds] = {"ndcg10": {v: float(np.mean(list(s.values()))) for v, s in perq.items()},
                           "hub_share_zero": M.hubness(Z, D), "hub_share_zero_qcenter": M.hubness(M.unit(Z - mu), D),
                           "per_query": {v: [s[q] for q in data["q_ids"]] for v, s in perq.items()}}
        print(ds, {v: round(x, 4) for v, x in rec["sets"][ds]["ndcg10"].items()}, flush=True)
    rec["mean4"] = {v: float(np.mean([rec["sets"][s]["ndcg10"][v] for s in M.SETS])) for v in variants}
    RESULT.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec["mean4"], indent=1))


if __name__ == "__main__":
    main()
