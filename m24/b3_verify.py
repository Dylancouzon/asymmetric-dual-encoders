"""Independent checks for a three-model B3 corpus. All inputs are in memory."""

import hashlib
import math

import numpy as np


DEPTH = 10
DIM = 1024
MODELS = 3
BLOCK = 4096
MARGIN = 1e-10


def _scores(qids, doc_ids, gold, idx, sim):
    """Validate ranking structure and calculate each query's nDCG directly."""
    documents = set(doc_ids)
    if len(documents) != len(doc_ids) or any(not isinstance(key, str) or not key for key in documents):
        raise ValueError("document IDs must be unique nonempty strings")
    queries = set(qids)
    if (len(queries) != len(qids) or any(not isinstance(key, str) or not key for key in queries)
            or set(gold) != queries):
        raise ValueError("query IDs or judgment coverage")
    if idx.min() < 0 or idx.max() >= len(doc_ids) or not np.isfinite(sim).all():
        raise ValueError("ranking row or similarity outside valid range")

    scores = np.zeros((MODELS, len(qids)), dtype=np.float64)
    discounts = [math.log2(rank + 2) for rank in range(DEPTH)]
    for i, query_id in enumerate(qids):
        grades = gold[query_id]
        if any(doc not in documents or not isinstance(gain, (int, np.integer)) for doc, gain in grades.items()):
            raise ValueError(f"invalid judgment at query row {i}")
        ideal = sorted((max(0, int(gain)) for gain in grades.values()), reverse=True)[:DEPTH]
        ideal_dcg = sum(gain / discount for gain, discount in zip(ideal, discounts))
        for model in range(MODELS):
            returned = [doc_ids[row] for row in idx[model, i]]
            if query_id in returned or len(set(returned)) != DEPTH:
                raise ValueError(f"self-match or duplicate at model {model}, query row {i}")
            ordering = list(zip(-sim[model, i], returned, strict=True))
            if ordering != sorted(ordering):
                raise ValueError(f"invalid similarity/ID order at model {model}, query row {i}")
            if ideal_dcg:
                dcg = sum(max(0, int(grades.get(doc, 0))) / discount
                          for doc, discount in zip(returned, discounts, strict=True))
                scores[model, i] = dcg / ideal_dcg
    return scores


def _check_ranks(q, d, qids, doc_ids, selected, idx, sim):
    """Prove the sampled top tens by beating or excluding the verified cutoff."""
    vectors = q[:, selected].reshape(-1, DIM).astype(np.float64)
    cutoffs = []
    returned = []
    for model in range(MODELS):
        for j, i in enumerate(selected):
            vector = vectors[model * len(selected) + j]
            rows = idx[model, i]
            for row, given in zip(rows, sim[model, i], strict=True):
                if math.fsum(vector * d[row]) != given:
                    raise ValueError(f"wrong exact similarity at model {model}, query row {i}")
            cutoffs.append((-sim[model, i, -1], doc_ids[rows[-1]]))
            returned.append(set(rows))

    for start in range(0, len(d), BLOCK):
        block = d[start:start + BLOCK].astype(np.float64)
        if not np.all(np.einsum("ij,ij->i", block, block, optimize=False) <= 4):
            raise ValueError("document vector is non-finite or has norm above two")
        approximate = np.einsum("qi,di->qd", vectors, block, optimize=False)
        for lane, (negative_cutoff, cutoff_id) in enumerate(cutoffs):
            model, j = divmod(lane, len(selected))
            i = selected[j]
            # The 1024 products are individually exact. The sum of their absolute
            # values is at most four, so this margin covers binary64 summation error.
            for offset in np.flatnonzero(approximate[lane] >= -negative_cutoff - MARGIN):
                row = start + offset
                key = doc_ids[row]
                if key == qids[i] or row in returned[lane]:
                    continue
                exact = math.fsum(vectors[lane] * block[offset])
                if (-exact, key) < (negative_cutoff, cutoff_id):
                    raise ValueError(f"missing exact top-ten document at model {model}, query row {i}")


def check(q, d, qids, doc_ids, gold, idx, sim, ndcg):
    """Validate all pairs and independently prove three SHA-256-selected top tens per model."""
    n = len(qids)
    if (n < 1 or len(doc_ids) <= DEPTH + 1 or q.shape != (MODELS, n, DIM) or q.dtype != np.float32
            or d.shape != (len(doc_ids), DIM) or d.dtype != np.float16
            or idx.shape != (MODELS, n, DEPTH) or idx.dtype != np.int64
            or sim.shape != idx.shape or sim.dtype != np.float64
            or ndcg.shape != (MODELS, n) or ndcg.dtype != np.float64):
        raise ValueError("unexpected vector, ranking, or metric shape/dtype")
    if not np.isfinite(ndcg).all() or not np.all(np.einsum("mqi,mqi->mq", q, q, dtype=np.float64,
                                                          optimize=False) <= 4):
        raise ValueError("non-finite metric or invalid query vector")
    computed = _scores(qids, doc_ids, gold, idx, sim)
    error = float(np.max(np.abs(computed - ndcg)))
    if error > 1e-12:
        raise ValueError(f"nDCG differs from independent computation by {error}")

    fingerprints = [hashlib.sha256(key.encode()).hexdigest() for key in qids]
    selected = sorted(range(n), key=lambda i: (fingerprints[i], qids[i]))[:3]
    _check_ranks(q, d, qids, doc_ids, selected, idx, sim)
    return dict(queries=n, documents=len(doc_ids), sampled=[fingerprints[i] for i in selected],
                ndcg_max_abs_error=error, mean_ndcg=[math.fsum(row) / n for row in computed])
