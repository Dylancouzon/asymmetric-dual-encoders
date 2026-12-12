"""Build one collection-specific FastEmbed Zero table from existing Stella vectors.

The caller supplies a sequence of document texts and their unit or unnormalized
Stella document vectors in the same order, plus a sample of unlabeled queries.
No torch, network, evaluation data, or special cache layout is required.
"""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.numpy import load_file, save_file
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

V1 = "fa798c355d9bc602f8314d7ca411c27467787cee19ad15e25390c2f9aaec37d0"
TOKENIZER = "997eaeff157a7d4db899b8f2278ad3db6e323e609ae956b9c5035550f581eeee"


def _base(path):
    for name, digest in [("model.safetensors", V1), ("tokenizer.json", TOKENIZER)]:
        if sha256((path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected the pinned Zero v1 {name}.")
    tensors = load_file(path / "model.safetensors")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.no_padding()
    return tokenizer, tensors["embeddings"] * tensors["weights"][:, None]


def _counts(tokenizer, texts, vocab):
    terms, offsets = [], [0]
    for lo in range(0, len(texts), 512):
        for enc in tokenizer.encode_batch_fast(list(texts[lo:lo+512])):
            terms.extend(enc.ids[1:-1])
            offsets.append(len(terms))
    matrix = csr_matrix((np.ones(len(terms), dtype="f"), terms, offsets),
                        shape=(len(texts), vocab))
    matrix.sum_duplicates()
    return matrix


def _collection(tokenizer, texts, vectors, vocab, chunk):
    n = len(texts)
    if n < 2 or vectors.shape != (n, 1024) or chunk < 1:
        raise ValueError("Pass at least two aligned texts and 1024d vectors, and a positive chunk size.")
    df = np.zeros(vocab, dtype=np.int64)
    total = np.zeros(1024, dtype=np.float64)
    norms = np.empty(n, dtype=np.float32)
    tokens = 0
    with TemporaryDirectory(prefix="zero-postings-") as temp:
        for lo in range(0, n, chunk):
            sl = slice(lo, lo + chunk)
            docs = np.asarray(vectors[sl], dtype="f")
            norms[sl] = np.linalg.norm(docs, axis=1)
            if not np.isfinite(norms[sl]).all() or (norms[sl] <= 1e-12).any():
                raise ValueError("Document vectors must be finite and nonzero.")
            total += (docs / norms[sl, None]).sum(axis=0, dtype=np.float64)
            tf = _counts(tokenizer, texts[sl], vocab)
            tokens += int(tf.data.sum(dtype=np.float64))
            df += np.bincount(tf.indices, minlength=vocab)
            np.savez(Path(temp)/f"{lo}.npz", ptr=tf.indptr, ids=tf.indices, tf=tf.data.astype('uint16'))
        if tokens == 0:
            raise ValueError("The collection has no lexical tokens.")
        mean = (total / n).astype("f")
        sums = np.zeros((vocab, 1024), dtype="f")
        for lo in range(0, n, chunk):
            sl = slice(lo, lo + chunk)
            docs = np.asarray(vectors[sl], dtype="f") / norms[sl, None]
            with np.load(Path(temp)/f"{lo}.npz") as block:
                tf = csr_matrix((block["tf"].astype("f"), block["ids"], block["ptr"]),
                                shape=(len(docs), vocab))
            lengths = np.asarray(tf.sum(axis=1)).ravel().astype("d")
            penalty = 1.2 * (.25 + .75 * lengths / (tokens / n))
            tf.data[:] = 2.2 * tf.data / (tf.data + np.repeat(penalty, np.diff(tf.indptr)))
            sums += tf.T.tocsr() @ (docs - mean)
    idf = np.log((n + 1) / (df + .5)).astype("f")
    idf[df == 0] = 0
    idf[[101,102]] = 0
    return sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12) * idf[:,None]


def build_table(base, texts, vectors, calibration_queries, output, *, chunk=16384):
    """Write into a new directory. Use only documents from one access boundary."""
    base, output = Path(base), Path(output)
    if output.exists():
        raise FileExistsError(output)
    tokenizer, rows = _base(base)
    hints = _collection(tokenizer, texts, vectors, len(rows), chunk)
    ratios = []
    for enc in tokenizer.encode_batch_fast(list(calibration_queries)):
        ids, counts = np.unique(enc.ids, return_counts=True)
        weights = np.sqrt(counts, dtype="f")[:, None]
        norm = np.linalg.norm((hints[ids] * weights).sum(0))
        if norm > 1e-6:
            ratios.append(np.linalg.norm((rows[ids] * weights).sum(0)) / norm)
    if not ratios:
        raise ValueError("No calibration queries matched a nonzero collection direction.")
    k = float(.25 * np.median(ratios))
    rows += k * hints
    scale = np.maximum(np.abs(rows).max(axis=1), 1e-12) / 127
    codes = np.rint(rows / scale[:,None]).clip(-127,127).astype("int8")
    record = dict(base_sha256=V1, documents=len(texts), calibration_matches=len(ratios),
                  coefficient=k, dim=1024, rows=len(rows), status="experimental")
    output.mkdir(parents=True, exist_ok=False)
    try:
        save_file({"embeddings": codes, "weights": scale}, str(output/"model.safetensors"))
        shutil.copyfile(base/"tokenizer.json", output/"tokenizer.json")
        (output/"build.json").write_text(json.dumps(record, indent=2)+"\n")
    except BaseException:
        shutil.rmtree(output)
        raise
    return record
