"""Exploratory Zero scalar gates fitted to cosine gradients from Stella."""
import json
import os
from pathlib import Path
import resource
import time

os.environ.update(
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    VECLIB_MAXIMUM_THREADS="2",
    RAYON_NUM_THREADS="2",
    TOKENIZERS_PARALLELISM="false",
)

import numpy as np

import shared


def flatten(ids):
    lengths = np.fromiter(map(len, ids), dtype=np.int64, count=len(ids))
    starts = np.r_[0, lengths.cumsum()[:-1]]
    return np.concatenate(ids).astype(np.int64), lengths, starts


def features(tokens, lengths, starts, kinds, vocab):
    previous = np.roll(tokens, 1)
    previous[starts] = vocab
    offset = np.arange(len(tokens)) - np.repeat(starts, lengths)
    end = np.repeat(lengths - 1, lengths)
    position = np.select([offset == 1, offset == end - 1], [1, 2], default=0)
    length_bin = np.repeat(np.searchsorted([4, 8, 16], lengths), lengths)
    coarse = (((length_bin * 3 + position) * 5 + kinds[previous]) * vocab) + tokens
    return previous * vocab + tokens, coarse


def derivatives(rows, ids, teacher, unigram):
    """Differentiate cosine over one scalar per token occurrence at current weights."""
    for start in range(0, len(ids), 128):
        texts = ids[start : start + 128]
        tokens, lengths, begins = flatten(texts)
        slots = np.repeat(np.arange(len(texts)), lengths)
        _, inverse, counts = np.unique(slots * len(rows) + tokens, return_inverse=True, return_counts=True)
        saturated = np.sqrt(counts[inverse], dtype=np.float32)
        contributions = rows[tokens] / saturated[:, None]
        summed = np.add.reduceat(contributions * unigram[tokens, None], begins, axis=0)
        norms = np.maximum(np.linalg.norm(summed, axis=1), 1e-12)
        unit = summed / norms[:, None]
        targets = teacher[start : start + len(texts)]
        cosine = np.einsum("ij,ij->i", unit, targets)
        row_unit = np.einsum("ij,ij->i", contributions, unit[slots])
        row_target = np.einsum("ij,ij->i", contributions, targets[slots])
        orthogonal_norm_sq = np.einsum("ij,ij->i", contributions, contributions) - row_unit ** 2
        gradient = (row_target - cosine[slots] * row_unit) / norms[slots]
        curvature = np.maximum(cosine[slots], 0.1) * np.maximum(orthogonal_norm_sq, 0) / norms[slots] ** 2
        yield tokens, lengths, begins, gradient, curvature, float(cosine.sum())


def group_stats(keys, gradients, curvatures):
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return unique, counts, np.bincount(inverse, gradients), np.bincount(inverse, curvatures)


def gate_fit(keys, gradients, curvatures, base, vocab, min_count, prior_examples, center=False):
    keys, counts, grad, curve = group_stats(keys, gradients, curvatures)
    typical_curvature = curvatures.mean()
    if center:
        tokens = keys % vocab
        parent_grad = np.bincount(tokens, grad, minlength=vocab)
        parent_curve = np.bincount(tokens, curve, minlength=vocab)
        parent_slope = parent_grad / np.maximum(parent_curve, 1e-12)
        grad -= curve * parent_slope[tokens]
    keep = counts >= min_count
    keys = keys[keep]
    delta = grad[keep] / (curve[keep] + prior_examples * typical_curvature)
    values = np.clip(base[keys % vocab] + 0.7 * np.clip(delta, -0.75, 1.0), 0.25, 2.5)
    return dict(zip(keys.tolist(), values.astype(np.float16).tolist()))


def token_kinds(enc):
    vocab = len(enc.rows)
    kinds = np.zeros(vocab + 1, dtype=np.int64)
    for token_id in range(vocab):
        token = enc.tokenizer.id_to_token(token_id)
        if token.startswith("##"):
            kinds[token_id] = 1
        elif token.isdecimal():
            kinds[token_id] = 2
        elif not token.isalnum():
            kinds[token_id] = 3
    kinds[-1] = 4
    return kinds


def encoder(enc, unigram, kinds, table=None, feature=0):
    def encode(ids):
        if not len(ids):
            return enc._fallback
        tokens = np.asarray(ids, dtype=np.int64)
        _, inverse, counts = np.unique(tokens, return_inverse=True, return_counts=True)
        weights = unigram[tokens]
        if table is not None:
            keys = features(tokens, np.array([len(tokens)]), np.array([0]), kinds, len(enc.rows))[feature]
            weights = np.fromiter(
                (table.get(key, fallback) for key, fallback in zip(keys, weights)),
                dtype=np.float32,
                count=len(tokens),
            )
        weights /= np.sqrt(counts[inverse], dtype=np.float32)
        vec = (enc.rows[tokens] * weights[:, None]).sum(0) / max(float(weights.sum()), 1e-6)
        if float(np.linalg.norm(vec)) <= 1e-6:
            return enc._fallback
        return vec

    return encode


def cosine(encode, ids, teacher):
    vecs = np.stack([encode(tokens) for tokens in ids])
    norms = np.maximum(np.linalg.norm(vecs, axis=1), 1e-12)
    return float(np.mean(np.einsum("ij,ij->i", vecs, teacher) / norms))


def context_tables(enc, ids, teacher, base, kinds, center):
    vocab = len(enc.rows)
    left_keys, coarse_keys, gradients, curvatures = [], [], [], []
    for tokens, lengths, starts, grad, curve, _ in derivatives(enc.rows, ids, teacher, base):
        left, coarse = features(tokens, lengths, starts, kinds, vocab)
        left_keys.append(left)
        coarse_keys.append(coarse)
        gradients.append(grad)
        curvatures.append(curve)
    left_keys = np.concatenate(left_keys)
    coarse_keys = np.concatenate(coarse_keys)
    gradients = np.concatenate(gradients)
    curvatures = np.concatenate(curvatures)
    # Keep query boundary weights global in the exact-pair arm.
    ordinary = ~np.isin(left_keys % vocab, [101, 102])
    left = gate_fit(
        left_keys[ordinary], gradients[ordinary], curvatures[ordinary], base, vocab,
        min_count=4, prior_examples=20, center=center,
    )
    coarse = gate_fit(
        coarse_keys, gradients, curvatures, base, vocab, min_count=6, prior_examples=25, center=center,
    )
    return left, coarse


def main():
    begin = time.monotonic()
    limit = int(os.environ.get("M24_CONTEXT_LIMIT", "50000"))
    enc, all_ids, targets = shared.training(limit=limit)
    holdout = min(2048, len(all_ids) // 5)
    ids, teacher = all_ids[:-holdout], targets[:-holdout]
    kinds = token_kinds(enc)
    vocab = len(enc.rows)
    v1 = np.ones(vocab, dtype=np.float32)
    unigram = v1.copy()
    for step in range(2):
        grad = np.zeros(vocab, dtype=np.float64)
        curve = np.zeros(vocab, dtype=np.float64)
        total_cosine = 0.0
        observations = 0
        for tokens, _, _, g, h, c in derivatives(enc.rows, ids, teacher, unigram):
            np.add.at(grad, tokens, g)
            np.add.at(curve, tokens, h)
            total_cosine += c
            observations += len(tokens)
        prior = 12 * curve.sum() / observations
        delta = np.clip(grad / (curve + prior), -0.75, 1.0)
        unigram = np.clip(unigram + 0.65 * delta, 0.25, 2.5).astype(np.float32)
        print(f"unigram round {step + 1} previous cosine {total_cosine / len(ids):.6f}", flush=True)

    left, coarse = context_tables(enc, ids, teacher, unigram, kinds, center=False)
    v1_left, v1_coarse = context_tables(enc, ids, teacher, v1, kinds, center=True)
    conditionals = {
        "cosine_left_token": (unigram, left, 0),
        "cosine_query_context": (unigram, coarse, 1),
        "v1_centered_left_token": (v1, v1_left, 0),
        "v1_centered_query_context": (v1, v1_coarse, 1),
    }
    arms = {"cosine_unigram": encoder(enc, unigram, kinds)}
    arms.update({name: encoder(enc, base, kinds, table, feature) for name, (base, table, feature) in conditionals.items()})
    for tokens in all_ids[-32:]:
        pooled = encoder(enc, v1, kinds)(tokens)
        np.testing.assert_allclose(shared.unit(pooled), enc._encode_ids(tokens), atol=1e-6)
    heldout = {"zero_v1": cosine(enc._encode_ids, all_ids[-holdout:], targets[-holdout:])}
    heldout.update({name: cosine(fn, all_ids[-holdout:], targets[-holdout:]) for name, fn in arms.items()})
    metadata = {
        "fit_rows": len(ids),
        "heldout_rows": holdout,
        "mean_heldout_teacher_cosine": heldout,
        "context_entries": {name: len(table) for name, (_, table, _) in conditionals.items()},
        "context_sidecar_packed_bytes_uint32_key_fp16_value": {
            name: 6 * len(table) for name, (_, table, _) in conditionals.items()
        },
        "unigram_sidecar_packed_bytes_fp32": 4 * vocab,
        "followup_after_first_exploratory_run": ["v1_centered_left_token", "v1_centered_query_context"],
        "fit_and_holdout_seconds": time.monotonic() - begin,
        "pre_eval_peak_rss_mac_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    print(json.dumps(metadata), flush=True)
    shared.evaluate(enc, arms, str(Path(__file__).with_suffix(".json")), metadata)
    print(f"total seconds {time.monotonic() - begin:.2f}", flush=True)


if __name__ == "__main__":
    main()
