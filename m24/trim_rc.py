"""Private development screen for physically trimmed D19 vocabularies."""

from collections import Counter
import hashlib
import gzip
import os
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np
from safetensors.numpy import save_file

from fastzero import (
    Assets, DEFAULT, FIELDS, LIB, LIBRARY, MODEL, MODELS, N, SIDE, Terms,
    LocalTextEmbedding, TermZero, Tokenizer, ZeroQueries, ct, load_safetensors, sha, validate,
)
from fastzero_test import checked, sources
from native_build import index
from public_eval import TASKS, evaluate, verify
from public_words import DUMP, PIN, read, save


ROOT = Path("m24")
OUT = Path("work/m24/trim_rc")
TRAIN = Path("work/m24/natural/questions.npz")
BUDGETS = {"trim160": 160_000, "trim260": 260_000, "trim360": 360_000}
ROW_FIELDS = ("extra", "scale", "projection", "rest", "residual", "alpha")
U57 = "0d8b1f7acf732d6c79c30c0db51fde720dae232654ee9959c75e564427ee7703"
LIMIT_SECONDS = 900


class TrimTerms(TermZero):
    def __init__(self, directory):
        build = read(directory / "build.json")
        n = build["rows"]
        model = directory / "model.safetensors"
        vocab = directory / "tokenizer.json"
        library = directory / "terms.dylib"
        if (sys.byteorder != "little" or n not in BUDGETS.values() or sha(model) != build["model"]
                or sha(vocab) != MODELS["tokenizer.json"] or sha(library) != LIBRARY):
            raise ValueError("trim package")
        self.tok = Tokenizer.from_file(str(vocab))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=512)
        if self.tok.get_vocab_size() != N:
            raise ValueError("tokenizer")
        self.arrays = a = load_safetensors(model, mmap=True)
        a["flags"] = a["flags"].view("<u2")
        if any(x.flags.writeable or not isinstance(x, np.memmap) for x in a.values()):
            raise ValueError("read-only mapping required")
        validate(a, 2, n)
        self.assets = Terms(
            Assets(*(a[k].ctypes.data for k in FIELDS), 2), *(a[k].ctypes.data for k in SIDE),
        )
        self.run = ct.CDLL(str(library.resolve())).encode_terms
        self.run.argtypes = [ct.POINTER(Terms), ct.c_void_p, ct.c_int] + [ct.c_void_p] * 5
        self.run.restype = ct.c_int


class TrimQueries(ZeroQueries):
    def warmup(self, lengths=None):
        if self._native is None:
            with self._lock:
                if self._native is None:
                    self._native = TrimTerms(self.path)


class TrimEmbedding(LocalTextEmbedding):
    EMBEDDINGS_REGISTRY = [TrimQueries]


def deadline(start):
    if time.monotonic() - start > LIMIT_SECONDS:
        raise TimeoutError("trim evaluation cap")


def inputs():
    parity = read(ROOT / "d19.json")
    if (checked() != parity["conversion"] or parity["scripts"] != sources()
            or parity["conversion"]["model"] != MODEL or sha(ROOT / "u57.json") != U57):
        raise ValueError("D19 and U57 provenance")
    quality = read(ROOT / "u57.json")
    if sha(ROOT / "u57.npz") != quality["paired"]:
        raise ValueError("U57 packed hits")
    replay = read(ROOT / "d20.json")
    if (replay["reference"] != U57 or sha(TRAIN) != replay["questions"]
            or sha(DUMP) != PIN or replay["export"] != PIN):
        raise ValueError("input replay")
    return quality, replay


def title_counts(catalog, expected, start):
    counts = Counter()
    pattern = re.compile(r"[^\W_]+")
    with gzip.open(DUMP, "rt", encoding="utf-8") as stream:
        if next(stream) != "page_title\n":
            raise ValueError("title dump header")
        for row, line in enumerate(stream, 1):
            for word in pattern.findall(line):
                if word.isascii() and (key := word.lower()) in catalog:
                    counts[key] += 1
            if row % 1_000_000 == 0:
                deadline(start)
    if row != expected:
        raise ValueError("title count")
    return counts


def rank_terms(parent, replay, start):
    a = parent.arrays
    ptr, piece = a["ptr"], a["piece"]
    keys = [tuple(piece[lo:hi].tolist()) for lo, hi in zip(ptr[:-1], ptr[1:], strict=True)]
    key_index = {key: k for k, key in enumerate(keys)}
    if len(key_index) != len(keys):
        raise ValueError("duplicate parent keys")
    with np.load(TRAIN, allow_pickle=False) as f:
        ids, offsets = f["ids"], f["ptr"]
    if (len(offsets) != replay["n"] + 1 or offsets[0] != 0 or offsets[-1] != len(ids)
            or np.diff(offsets).min() < 3 or not (ids[offsets[:-1]] == 101).all()
            or not (ids[offsets[1:] - 1] == 102).all()):
        raise ValueError("training token layout")
    continuation = (a["flags"] & 256 != 0).tolist()
    training = np.zeros(len(keys), dtype="i8")
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        tokens = ids[lo + 1:hi - 1].tolist()
        left = 0
        while left < len(tokens):
            right = left + 1
            while right < len(tokens) and continuation[tokens[right]]:
                right += 1
            if 2 <= right - left <= 32:
                hit = key_index.get(tuple(tokens[left:right]))
                if hit is not None:
                    training[hit] += 1
            left = right
    del key_index
    words = []
    for lo in range(0, len(keys), 8192):
        words.extend(parent.tok.decode_batch([list(k) for k in keys[lo:lo + 8192]]))
    catalog = set(words)
    if len(catalog) != len(keys) or any(not (w.isascii() and w.isalnum()) for w in catalog):
        raise ValueError("parent lexical spellings")
    title = title_counts(catalog, replay["titles"], start)
    freq = np.array([title[w] for w in words], dtype="i8")
    short = a["features"][N:, 5] == 4
    numeric = np.array([w.isdigit() for w in words])
    priority = short | numeric
    if priority.sum() > min(BUDGETS.values()):
        raise ValueError("priority class exceeds smallest budget")
    ranked = np.lexsort((np.arange(len(keys)), -freq, -training, -priority.astype("i1")))
    return ranked, keys, words, training, freq, priority


def build(name, selected, keys, parent, training, title, priority):
    dest = OUT / name
    dest.mkdir()
    a = parent.arrays
    ptr = np.cumsum([0, *(len(keys[i]) for i in selected)], dtype="i4")
    piece = np.fromiter((p for i in selected for p in keys[i]), dtype="i4", count=int(ptr[-1]))
    bucket, entry = index(ptr, piece)
    # Check all buckets against independently computed hashes of the original chains.
    hash_ids = np.zeros(len(selected), dtype="i4")
    for pos, row in enumerate(selected):
        for token in keys[row]:
            hash_ids[pos] = (131 * hash_ids[pos] + token) & 65535
    np.testing.assert_array_equal(np.sort(entry), np.arange(len(selected)))
    np.testing.assert_array_equal(hash_ids[entry], np.repeat(np.arange(65536), np.diff(bucket)))
    result = {k: a[k] for k in (*FIELDS, *SIDE)}
    result.update(ptr=ptr, piece=piece, bucket=bucket, entry=entry)
    for k in ROW_FIELDS:
        result[k] = a[k][selected]
    ids = np.r_[np.arange(N), N + selected]
    for k in ("features", "tags"):
        result[k] = a[k][ids]
    validate(result, 2, len(selected))
    result["flags"] = result["flags"].view("<i2")
    model = dest / "model.safetensors"
    save_file(result, str(model))
    for source in (DEFAULT / "tokenizer.json", LIB):
        shutil.copyfile(source, dest / source.name)
    packed = load_safetensors(model, mmap=True)
    if set(packed) != set(result):
        raise ValueError("model fields")
    for k, value in packed.items():
        np.testing.assert_array_equal(value.view("u1"), result[k].view("u1"))
    stamp = dict(
        rows=len(selected), model=sha(model), tokenizer=MODELS["tokenizer.json"], library=LIBRARY,
        bytes=sum((dest / k).stat().st_size for k in ("model.safetensors", "tokenizer.json", "terms.dylib")),
        retained=hashlib.sha256(selected.astype("<i4").tobytes()).hexdigest(),
        priority=int(priority[selected].sum()), seen_training=int(np.count_nonzero(training[selected])),
        training_occurrences=int(training[selected].sum()), title_occurrences=int(title[selected].sum()),
    )
    save(dest / "build.json", stamp)
    print(name, stamp, flush=True)
    return stamp


def encode_checked(encoder, texts, original, chains, remap):
    result = np.stack(list(encoder.query_embed(texts)))
    counts = Counter(total=len(texts), affected=0, fallback=0, added_fallback=0, removed_fallback=0)
    for i, (text, (before, segments, parent_cutoff)) in enumerate(zip(texts, original, strict=True)):
        expected = []
        affected = False
        for k in segments:
            if k < N:
                expected.append(k)
            elif remap[k - N] >= 0:
                expected.append(int(remap[k - N]) + N)
            else:
                expected.extend(chains[k - N])
                affected = True
        after, got, _, _, base = encoder.model._native.encode(text, inspect=True)
        if got != expected:
            raise ValueError("trimmed term segmentation")
        if result[i].tobytes() != after.tobytes() or (not affected and before.tobytes() != after.tobytes()):
            raise ValueError("unchanged vectors")
        cutoff = len(set(got[1:-1])) > 32
        if (cutoff or len(got) == 2) and not np.array_equal(after, base):
            raise ValueError("native cutoff")
        counts["affected"] += affected
        counts["fallback"] += cutoff
        counts["added_fallback"] += cutoff and not parent_cutoff
        counts["removed_fallback"] += parent_cutoff and not cutoff
    return result, dict(counts)


def parent_vectors(parent, texts):
    results = []
    for text in texts:
        v, seg, *_ = parent.encode(text, inspect=True)
        results.append((v, seg, len(set(seg[1:-1])) > 32))
    return results


def evaluate_trims(start):
    u57, replay = inputs()
    OUT.mkdir(mode=0o700, exist_ok=False)
    parent = LocalTextEmbedding().model._native
    ranked, chains, words, training, title, priority = rank_terms(parent, replay, start)
    print("training rows detected", np.count_nonzero(training), "priority", priority.sum(), flush=True)
    artifacts = {}
    remaps = {}
    for k, budget in BUDGETS.items():
        deadline(start)
        retained = np.sort(ranked[:budget])
        artifacts[k] = build(k, retained, chains, parent, training, title, priority)
        remaps[k] = mapping = np.full(len(chains), -1, dtype="i4")
        mapping[retained] = np.arange(budget, dtype="i4")

    def loader(rec):
        validation = {}
        assets = [DEFAULT / "model.safetensors", DEFAULT / "tokenizer.json", LIB]
        rec.update(
            script=sha(__file__), method=sha(ROOT / "TRIM_RC.md"), parent=U57, d19=sha(ROOT / "d19.json"),
            training=replay["questions"], title_export=PIN, packages=artifacts, validation=validation,
            parent_bytes=sum(p.stat().st_size for p in assets),
            selection=dict(priority=int(priority.sum()), training_types=int(np.count_nonzero(training)),
                           training_occurrences=int(training.sum()), title_occurrences=int(title.sum())),
        )
        encoders = {k: TrimEmbedding(specific_model_path=OUT / k) for k in BUDGETS}
        fixture = ["", "  ", "red red blue", "東京 café", "x " * 601, "what is 2024?"]
        for k in BUDGETS:
            present = np.flatnonzero(remaps[k] >= 0)
            absent = np.flatnonzero(remaps[k] < 0)
            fixture.extend(words[i] for i in np.r_[present[::4096], absent[::4096]])
        original = parent_vectors(parent, fixture)
        validation["fixtures"] = {
            k: encode_checked(encoders[k], fixture, original, chains, remaps[k])[1] for k in BUDGETS
        }

        def encode(task, texts, _):
            deadline(start)
            original = parent_vectors(parent, texts)
            receipt = u57["validation"][task]["terms2"]
            if (sum(cut for _, _, cut in original) != receipt["skipped"]
                    or sum(len(s) == 2 for _, s, _ in original) != receipt["empty"]):
                raise ValueError("parent fallback flags")
            vectors = {"u57": np.stack([v for v, _, _ in original])}
            validation[task] = {}
            for k, encoder in encoders.items():
                vectors[k], validation[task][k] = encode_checked(encoder, texts, original, chains, remaps[k])
                deadline(start)
            return vectors
        return encode

    contrasts = [(k, b) for k in BUDGETS for b in ("u57", "v1")] + [("u57", "v1")]
    evaluate("trim_rc", loader, contrasts)
    check_flags()
    print("seconds", round(time.monotonic() - start, 3), flush=True)


def check_flags():
    if sha(ROOT / "u57.json") != U57 or sha(ROOT / "u57.npz") != read(ROOT / "u57.json")["paired"]:
        raise ValueError("U57 receipt")
    with np.load(ROOT / "u57.npz") as original, np.load(ROOT / "trim_rc.npz") as trimmed:
        for task in TASKS:
            np.testing.assert_array_equal(original[task + "_terms2"], trimmed[task + "_u57"])
    print("All U57 hit flags matched", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] == ["verify"]:
        verify("trim_rc")
        check_flags()
    elif not sys.argv[1:]:
        evaluate_trims(time.monotonic())
    else:
        raise SystemExit("trim_rc.py [verify]")
