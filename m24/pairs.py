"""Exploratory lookup-only corrections from adjacent lexical classes."""

import hashlib
from functools import partial
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix

import shared


CLASS_COUNT = 64
CLUSTER_SAMPLE = 6144
CLUSTER_STEPS = 10
SEED = 20261211
RIDGE = 20.0
TRAINING_QUERIES = 50_000
BANK_SIZES = {
    "ordered": CLASS_COUNT**2,
    "unordered": CLASS_COUNT * (CLASS_COUNT + 1) // 2,
    "unigram": CLASS_COUNT,
}


def cluster_rows(rows, queries):
    counts = np.bincount(
        np.fromiter((token for ids in queries for token in ids[1:-1]), dtype=np.int32),
        minlength=len(rows),
    )
    directions = shared.unit(rows)
    eligible = np.flatnonzero((counts > 0) & np.any(rows != 0, axis=1))
    strengths = np.sqrt(counts[eligible], dtype=np.float64)
    rng = np.random.default_rng(SEED)
    sample = directions[rng.choice(
        eligible, size=min(CLUSTER_SAMPLE, len(eligible)), replace=False,
        p=strengths / strengths.sum(),
    )]
    centers = sample[rng.choice(len(sample), size=CLASS_COUNT, replace=False)]
    for _ in range(CLUSTER_STEPS):
        labels = np.argmax(sample @ centers.T, axis=1)
        new_centers = np.zeros_like(centers)
        np.add.at(new_centers, labels, sample)
        empty = ~np.any(new_centers, axis=1)
        new_centers[empty] = centers[empty]
        centers = shared.unit(new_centers)
    return np.argmax(directions @ centers.T, axis=1).astype(np.uint8)


def features(mode, classes, ids):
    groups = classes[np.asarray(ids[1:-1], dtype=np.int32)].astype(np.int32)
    if mode == "unigram":
        keys = groups
    elif mode == "ordered":
        keys = CLASS_COUNT * groups[:-1] + groups[1:]
    else:
        left = groups[:-1]
        right = groups[1:]
        high = np.maximum(left, right)
        keys = high * (high + 1) // 2 + np.minimum(left, right)
    unique, counts = np.unique(keys, return_counts=True)
    return unique, np.sqrt(counts.astype(np.float32) / max(len(keys), 1))


def fit_bank(mode, classes, queries, residual):
    indices = []
    weights = []
    offsets = [0]
    for ids in queries:
        keys, values = features(mode, classes, ids)
        indices.extend(keys.tolist())
        weights.extend(values.tolist())
        offsets.append(len(indices))
    design = csr_matrix(
        (np.asarray(weights, dtype=np.float32), indices, offsets),
        shape=(len(queries), BANK_SIZES[mode]),
    )
    gram = (design.T @ design).tocsc().toarray(order="F")
    gram.flat[::len(gram) + 1] += RIDGE
    rhs = np.asfortranarray(design.T @ residual)
    bank = cho_solve(cho_factor(gram, overwrite_a=True), rhs, overwrite_b=True)
    support = np.bincount(design.indices, minlength=len(bank))
    metadata = {
        "capacity": len(bank),
        "effective_rows": int((support > 0).sum()),
        "median_nonzero_support": float(np.median(support[support > 0])),
        "bank_bytes_float32": bank.nbytes,
    }
    return np.ascontiguousarray(bank), metadata


def encode(enc, classes, mode, bank, scale, ids):
    base = enc._encode_ids(ids)
    keys, weights = features(mode, classes, ids)
    return base + scale * (bank[keys] * weights[:, None]).sum(axis=0)


def main():
    started = perf_counter()
    enc, queries, targets = shared.training(limit=TRAINING_QUERIES)
    classes = cluster_rows(enc.rows, queries)
    for i, ids in enumerate(queries):
        base = enc._encode_ids(ids)
        targets[i] -= float(targets[i] @ base) * base
    print(f"Loaded rows and formed training residuals in {perf_counter() - started:.1f}s", flush=True)

    banks = {}
    fits = {}
    for mode in BANK_SIZES:
        stage = perf_counter()
        banks[mode], fits[mode] = fit_bank(mode, classes, queries, targets)
        print(f"Fit {mode} in {perf_counter() - stage:.1f}s ({fits[mode]})", flush=True)
    del targets, queries
    arms = {
        "ordered_half": partial(encode, enc, classes, "ordered", banks["ordered"], 0.5),
        "ordered_full": partial(encode, enc, classes, "ordered", banks["ordered"], 1.0),
        "unordered_half": partial(encode, enc, classes, "unordered", banks["unordered"], 0.5),
        "unordered_full": partial(encode, enc, classes, "unordered", banks["unordered"], 1.0),
        "unigram_half": partial(encode, enc, classes, "unigram", banks["unigram"], 0.5),
        "unigram_full": partial(encode, enc, classes, "unigram", banks["unigram"], 1.0),
    }
    shared.evaluate(enc, arms, "m24/pairs.json", {
        "method": "Ridge fit to unit Stella targets projected orthogonal to frozen Zero v1",
        "ridge": RIDGE,
        "class_count": CLASS_COUNT,
        "cluster_method": "Spherical k-means on lexical rows sampled by square root of training token frequency",
        "cluster_sample_upper_bound": CLUSTER_SAMPLE,
        "cluster_steps": CLUSTER_STEPS,
        "cluster_seed": SEED,
        "class_map_bytes": classes.nbytes,
        "class_map_sha256": hashlib.sha256(classes.tobytes()).hexdigest(),
        "fits": fits,
        "follow_up": "Matched half-scale controls added after the initial evaluation on the same four sets",
        "fit_wall_seconds": round(perf_counter() - started, 2),
    })


if __name__ == "__main__":
    main()
