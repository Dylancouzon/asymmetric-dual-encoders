"""Do the term statistics need to include the judged document? Random coverage stress test."""
import json
from pathlib import Path

import numpy as np

from build_table import _collection
from fold import inputs, calibrate, fold, SEED
import shared as s


def test_collection(name, calibration):
    data, docs = inputs(name)
    split = np.random.default_rng(SEED).permutation(len(docs)) % 2
    qids = data["q_ids"]
    models = [s.enc]
    for half in (0, 1):
        mask = split == half
        texts = [data["doc_texts"][i] for i in np.flatnonzero(mask)]
        hints = _collection(s.enc.tokenizer, texts, docs[mask], len(s.enc.rows), 16384)
        models.append(fold(s.enc, hints, calibration)[0])
    results = []
    for model in models:
        v = model.encode(data["q_texts"])
        scores = s.score(v, qids, docs, data["doc_ids"], data["qrels"])
        results.append(np.array([scores.get(q, 0.) for q in qids]))
    baseline, first, second = results
    by_id = dict(zip(data["doc_ids"], split))
    membership = []
    for q in qids:
        relevant = [d for d, grade in data["qrels"][q].items() if grade > 0]
        membership.append(by_id[relevant[0]] if len(relevant) == 1 else -1)
    keep = np.array(membership) >= 0
    which = np.array(membership)[keep]
    included = np.where(which == 0, first[keep], second[keep])
    absent = np.where(which == 0, second[keep], first[keep])
    boot = np.random.default_rng(SEED).integers(0, len(which), (5000,len(which)))
    return {
        "n": len(qids), "zero": float(baseline.mean()),
        "mean_of_two_half_indexes": float((first.mean()+second.mean())/2),
        "single_positive": {
            "n": len(which), "zero": float(baseline[keep].mean()),
            "included": float(included.mean()), "absent": float(absent.mean()),
            "included_minus_absent_ci": np.quantile((included-absent)[boot].mean(1),[.025,.975]).tolist(),
            "absent_minus_zero_ci": np.quantile((absent-baseline[keep])[boot].mean(1),[.025,.975]).tolist()
        }
    }


if __name__ == "__main__":
    dest = Path("m24/coverage.json")
    if dest.exists():
        raise FileExistsError(dest)
    ids = calibrate()
    report = {"status": "exploratory random split, full-index retrieval",
              "builder": s.sha_file("m24/build_table.py"), "script": s.sha_file(__file__)}
    for d in ("scifact", "fiqa"):
        report[d] = test_collection(d,ids)
        print(d,report[d],flush=True)
    dest.write_text(json.dumps(report,indent=2)+"\n")
