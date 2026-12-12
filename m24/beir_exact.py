"""Numerical core for the descriptive BEIR-15 comparison."""

import heapq
from itertools import chain
import math

import numpy as np


DEPTH = 10
MARGIN = 1e-10
MODELS = ("v1", "v2")
TASKS = (
    "scifact", "nfcorpus", "scidocs", "trec-covid", "fiqa", "arguana",
    "fever", "dbpedia-entity", "cqadupstack", "msmarco", "nq",
    "hotpotqa", "webis-touche2020", "quora", "climate-fever",
)
FORUMS = tuple(f"cqadup-{name}" for name in (
    "android", "english", "gaming", "gis", "mathematica", "physics",
    "programmers", "stats", "tex", "unix", "webmasters", "wordpress",
))
MEMBERS = {task: FORUMS if task == "cqadupstack" else (task,) for task in TASKS}
CORPORA = tuple(corpus for members in MEMBERS.values() for corpus in members)
DISCOUNTS = tuple(1 / math.log2(i + 2) for i in range(DEPTH))


def _self_indices(query_ids, document_ids):
    lookup = dict.fromkeys(query_ids, -1)
    if len(lookup) != len(query_ids) or any(not isinstance(k, str) or not k for k in lookup):
        raise ValueError("query IDs must be unique nonempty strings")
    seen = set()
    for i, key in enumerate(document_ids):
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("document IDs must be unique nonempty strings")
        seen.add(key)
        if key in lookup:
            lookup[key] = i
    return np.fromiter(lookup.values(), dtype=np.int64, count=len(lookup))


def _check_norm(rows):
    squared = np.einsum("ij,ij->i", rows, rows, optimize=False)
    if not np.all(squared <= 4):
        raise ValueError("vectors must be finite with norm at most two")


def rank(queries, documents, query_ids, document_ids, *, doc_block=16384, query_block=64):
    """Return top-ten document row indices and exact scores, padding with -1 and -inf.

    Queries can have shape [queries, dimensions] or [models, queries, dimensions].
    Documents can be a memory map. The caller supplies IDs in the matching row order.
    """
    queries = np.asarray(queries)
    documents = np.asarray(documents)
    if (queries.ndim not in (2, 3) or documents.ndim != 2 or queries.size == 0
            or not 0 < documents.shape[1] <= 1024 or len(documents) == 0
            or queries.shape[-1] != documents.shape[1] or queries.shape[-2] != len(query_ids)
            or len(documents) != len(document_ids) or queries.dtype != np.float32
            or documents.dtype != np.float16 or doc_block < 1 or query_block < 1):
        raise ValueError("vector shape, dtype, block size, or ID alignment")
    self_rows = _self_indices(query_ids, document_ids)
    flat = np.ascontiguousarray(queries, dtype=np.float64).reshape(-1, queries.shape[-1])
    _check_norm(flat)
    self_rows = np.tile(self_rows, len(flat) // len(self_rows))
    top_ids = np.full((len(flat), DEPTH), -1, dtype=np.int64)
    top_scores = np.full(top_ids.shape, -np.inf, dtype=np.float64)
    for start in range(0, len(documents), doc_block):
        block = np.ascontiguousarray(documents[start:start + doc_block], dtype=np.float64)
        _check_norm(block)
        cutoff_at = max(0, len(block) - DEPTH)
        for offset in range(0, len(flat), query_block):
            q = flat[offset:offset + query_block]
            approx = q @ block.T
            self_columns = self_rows[offset:offset + len(q)] - start
            masked = np.flatnonzero((self_columns >= 0) & (self_columns < len(block)))
            approx[masked, self_columns[masked]] = -np.inf
            local_cutoffs = np.partition(approx, cutoff_at, axis=1)[:, cutoff_at]
            for i, (row, vector) in enumerate(zip(approx, q, strict=True)):
                j = offset + i
                cutoff = max(local_cutoffs[i], top_scores[j, -1]) - MARGIN
                candidates = np.flatnonzero((row >= cutoff) & (row != -np.inf))
                if not len(candidates):
                    continue
                previous = [(-s, document_ids[int(k)], int(k))
                            for k, s in zip(top_ids[j], top_scores[j], strict=True) if k >= 0]
                new = ((-math.fsum(vector * block[k]), document_ids[start + int(k)], start + int(k))
                       for k in candidates)
                best = heapq.nsmallest(DEPTH, chain(previous, new))
                for position, (negative_score, _, index) in enumerate(best):
                    top_ids[j, position] = index
                    top_scores[j, position] = -negative_score
    shape = (*queries.shape[:-1], DEPTH)
    return top_ids.reshape(shape), top_scores.reshape(shape)


def ndcg(indices, query_ids, document_ids, qrels):
    """Score the ordered top-ten document row indices with linear-gain nDCG."""
    indices = np.asarray(indices)
    if (indices.ndim not in (2, 3) or indices.shape[-1] != DEPTH or not indices.size
            or indices.shape[-2] != len(query_ids) or indices.dtype.kind != "i"
            or len(set(query_ids)) != len(query_ids) or set(qrels) != set(query_ids)):
        raise ValueError("ranking shape or judgment query coverage")
    if indices.min() < -1 or indices.max() >= len(document_ids):
        raise ValueError("document row outside corpus")
    referenced = set()
    for judgments in qrels.values():
        for key, grade in judgments.items():
            if not isinstance(key, str) or not key or not isinstance(grade, (int, np.integer)):
                raise ValueError("judgment IDs and grades must be strings and integers")
            referenced.add(key)
    referenced.difference_update(document_ids)
    if referenced:
        raise ValueError("judgment document outside corpus")
    self_ids = set(query_ids).intersection(document_ids)

    ranks = indices.reshape(-1, len(query_ids), DEPTH)
    result = np.empty(ranks.shape[:2], dtype=np.float64)
    for i, query_id in enumerate(query_ids):
        judgments = qrels[query_id]
        ideal = sorted((g for g in judgments.values() if g > 0), reverse=True)[:DEPTH]
        ideal_dcg = math.fsum(g * w for g, w in zip(ideal, DISCOUNTS))
        expected_depth = min(DEPTH, len(document_ids) - (query_id in self_ids))
        for model, row in enumerate(ranks[:, i]):
            found = [document_ids[int(k)] for k in row if k >= 0]
            if (len(found) != expected_depth or query_id in found or len(set(found)) != len(found)
                    or (row[:len(found)] < 0).any()):
                raise ValueError("ranking is incomplete or contains self, duplicates, or invalid padding")
            dcg = math.fsum(max(0, judgments.get(key, 0)) * weight
                            for key, weight in zip(found, DISCOUNTS))
            result[model, i] = dcg / ideal_dcg if ideal_dcg else 0
    return result.reshape(indices.shape[:-1])


def _means(rows):
    return {key: math.fsum(row[key] for row in rows) / len(rows)
            for key in (*MODELS, "delta")}


def aggregate(rows, expected_counts):
    """Require complete paired scores for the 26 physical corpora before aggregating."""
    if set(rows) != set(CORPORA) or set(expected_counts) != set(CORPORA):
        raise ValueError("a full BEIR-15 mean requires all physical corpora")
    per_corpus = {}
    for corpus in CORPORA:
        pair = rows[corpus]
        if set(pair) != set(MODELS):
            raise ValueError(f"{corpus}: both models are required")
        v1, v2 = (pair[k] for k in MODELS)
        n = expected_counts[corpus]
        if (not isinstance(n, (int, np.integer)) or n <= 0 or len(v1) != n
                or v1.keys() != v2.keys() or any(not isinstance(k, str) or not k for k in v1)):
            raise ValueError(f"{corpus}: paired query coverage")
        first = np.array(list(v1.values()), dtype=np.float64)
        second = np.fromiter((v2[k] for k in v1), dtype=np.float64, count=n)
        if not ((first >= 0) & (first <= 1) & (second >= 0) & (second <= 1)).all():
            raise ValueError(f"{corpus}: invalid nDCG")
        per_corpus[corpus] = dict(n=int(n), v1=math.fsum(first) / n, v2=math.fsum(second) / n,
                                  delta=math.fsum(second - first) / n)
    datasets = {task: _means([per_corpus[corpus] for corpus in members])
                for task, members in MEMBERS.items()}
    return dict(datasets=datasets, per_corpus=per_corpus, mean=_means(list(datasets.values())))
