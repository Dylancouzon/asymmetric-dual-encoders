"""B1 corpus-only recovery on the Studio. No query or judgment inputs."""

import argparse
import fcntl
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import time

import numpy as np

import transfer_docs as io


ROOT = Path("work/m24/beir_docs")
SOURCES = Path("m24/beir_documents.json")
SOURCE_HASH = "4731ad79beb0e590fa62535276650b5a184a6a0c1b92dd5b8d18bb73f5db32fb"
TEACHER_HASH = "bdf8f413a0c9f1477ba6a41500f90ef21665bea7c82249fae3e968ac80275dc6"
REPO = "NovaSearch/stella_en_400M_v5"
BATCH_TOKENS = 8192
MAX_LENGTH = 512
LIMIT = 12 * 3600
DIM = 1024


def pinned_corpora():
    if io.sha(SOURCES) != SOURCE_HASH:
        raise ValueError("corpus pin file changed")
    data = io.read(SOURCES)["data"]
    if len(data) != 26:
        raise ValueError("incomplete corpus roster")
    for row in data.values():
        if not row["files"] or row["count"] <= 0:
            raise ValueError("missing corpus metadata")
        for name, item in row["files"].items():
            if (not re.fullmatch(r"corpus/corpus-\d{5}-of-\d{5}\.parquet|corpus\.jsonl", name)
                    or not re.fullmatch(r"[a-f0-9]{64}", item["sha"]) or item["size"] <= 0):
                raise ValueError("invalid corpus-only file pin")
    return data


def source_files(root, row, fetch=False):
    paths = []
    for name, item in sorted(row["files"].items()):
        path = root / "source" / name
        if fetch and not path.is_file():
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(row["source"], filename=name, revision=row["revision"],
                                         repo_type="dataset", endpoint="https://huggingface.co",
                                         token=False, local_dir=root / "source")
            if not Path(downloaded).samefile(path):
                raise ValueError("download path differs from corpus pin")
        if not path.is_file() or path.stat().st_size != item["size"] or io.sha(path) != item["sha"]:
            raise ValueError(f"corpus file integrity check failed for {name}")
        paths.append(path)
    return paths


def count_rows(paths):
    count = 0
    for path in paths:
        if path.suffix == ".jsonl":
            with path.open("rb") as stream:
                count += sum(bool(line.strip()) for line in stream)
        else:
            import pyarrow.parquet as pq

            count += pq.ParquetFile(path).metadata.num_rows
    return count


def text_row(row):
    key = row["_id"]
    title, body = row.get("title"), row["text"]
    if type(key) not in (int, str) or not str(key).strip():
        raise ValueError("invalid document ID")
    if any(value is not None and not isinstance(value, str) for value in (title, body)):
        raise ValueError("document title and body must be text")
    return str(key), f"{(title or '').strip()} {(body or '').strip()}".strip()


def corpus_rows(paths, step):
    for path in paths:
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield text_row(json.loads(line))
        else:
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(path)
            columns = ["_id", "text"]
            if "title" in parquet.schema_arrow.names:
                columns.append("title")
            for batch in parquet.iter_batches(batch_size=step, columns=columns, use_threads=False):
                for row in batch.to_pylist():
                    yield text_row(row)


def blocks(rows, step):
    while block := list(islice(rows, step)):
        ids, texts = zip(*block, strict=True)
        yield list(ids), list(texts)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def limits(root, started, torch=None):
    report = dict(seconds=time.monotonic() - started, load=os.getloadavg()[0],
                  disk_gib=shutil.disk_usage(root).free / 2**30,
                  driver_gib=torch.mps.driver_allocated_memory() / 2**30 if torch is not None else 0)
    if (report["seconds"] >= LIMIT or report["load"] > 26 or report["disk_gib"] < 100
            or report["driver_gib"] > 40):
        raise RuntimeError(f"Studio resource limit: {report}")
    return {key: round(value, 2) for key, value in report.items()}


def load_teacher():
    os.environ.update(HF_HUB_OFFLINE="1", M7_DEVICE="mps", M7_ENCODER="stella-400M-v5",
                      PYTORCH_ENABLE_MPS_FALLBACK="0", PYTORCH_MPS_FAST_MATH="0")
    cache_vars = ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE",
                  "PYTORCH_PRETRAINED_BERT_CACHE", "HF_MODULES_CACHE")
    if any(name in os.environ for name in cache_vars) or io.sha(io.PINS) != TEACHER_HASH:
        raise ValueError("teacher cache override or changed pin file")
    home = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
    snapshot = home / "hub/models--NovaSearch--stella_en_400M_v5/snapshots" / io.REV
    code = Path("m7src").resolve()
    pins = io.read(io.PINS)
    for category, folder in (("encoder", snapshot), ("code", code)):
        for name, expected in pins[category].items():
            if io.sha(folder / name) != expected:
                raise ValueError(f"teacher dependency changed: {name}")
    sys.path.insert(0, str(code))
    import teacher
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers.utils.hub import cached_file

    if (torch.__version__ != "2.8.0" or transformers.__version__ != "4.57.6"
            or platform.machine() != "arm64" or not torch.backends.mps.is_available()
            or Path(teacher.__file__).resolve() != code / "teacher.py" or teacher.TEACHER != REPO
            or teacher.TEACHER_REV != io.REV or teacher.DEVICE != "mps" or teacher.DOC_PREFIX
            or teacher.SPEC.post_dense != "2_Dense_1024" or teacher.SPEC.pooling != "mean"):
        raise ValueError("unexpected Studio teacher environment")
    for name in pins["encoder"]:
        resolve = hf_hub_download if name.startswith("2_Dense_1024/") else cached_file
        selected = resolve(REPO, name, revision=io.REV, local_files_only=True)
        if not selected or not Path(selected).samefile(snapshot / name):
            raise ValueError(f"teacher resolved a different file: {name}")
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")

    def embed(texts):
        return teacher.encode(texts, device="mps", dtype=torch.float32, prefix="", max_length=MAX_LENGTH,
                              batch_tokens=BATCH_TOKENS, model_id=REPO, revision=io.REV)

    return embed, torch, transformers.__version__


def validate(vectors, rows, dtype, atol):
    if vectors.dtype != dtype or vectors.shape != (rows, DIM):
        raise ValueError("unexpected document vector layout")
    if not np.allclose(np.linalg.norm(vectors.astype(np.float32, copy=False), axis=1), 1, atol=atol, rtol=0):
        raise ValueError("document vectors must be finite and unit length")


def checkpoint(path, identity, ids, texts, embed):
    receipt = path.with_suffix(".json")
    expected = dict(identity=identity, start=int(path.stem.removeprefix("shard_")), rows=len(ids),
                    ids=digest(ids), texts=digest(texts))
    existing = receipt.exists()
    if existing:
        record = io.read(receipt)
        if not path.is_file() or record != dict(expected, sha256=io.sha(path)):
            raise ValueError(f"checkpoint binding failed: {path.name}")
    else:
        fresh = embed(texts)
        validate(fresh, len(ids), np.float32, 1e-5)
        stored = fresh.astype(np.float16)
        validate(stored, len(ids), np.float16, 1e-3)
        io.write(path, stored)
        record = dict(expected, sha256=io.sha(path))
        io.write(receipt, record)
    stored = np.load(path, allow_pickle=False)
    validate(stored, len(ids), np.float16, 1e-3)
    return stored, record, existing


def agreement(small, block):
    validate(small, len(small), np.float32, 1e-5)
    larger = block[:len(small)].astype(np.float32)
    cosine = np.sum(small * larger, axis=1) / (np.linalg.norm(small, axis=1) * np.linalg.norm(larger, axis=1))
    result = float(cosine.min())
    if not result > 0.999:
        raise ValueError("first-block subset agreement failed")
    return result


def encode(root, name, row, step, limit_blocks):
    import pyarrow

    started = time.monotonic()
    limits(root, started)
    paths = source_files(root, row)
    if count_rows(paths) != row["count"]:
        raise ValueError("source row count differs from the archive")
    embed, torch, transformers_version = load_teacher()
    spec = dict(corpus=name, pins=SOURCE_HASH, source=row, teacher_pins=TEACHER_HASH, teacher_revision=io.REV,
                script=io.sha(__file__), helper=io.sha(io.__file__), host=platform.node(),
                machine=platform.machine(), macos=platform.mac_ver()[0], torch=torch.__version__,
                transformers=transformers_version, pyarrow=pyarrow.__version__, numpy=np.__version__,
                device="mps", compute="float32", storage="float16", dim=DIM, batch_tokens=BATCH_TOKENS,
                pooling="mean", projection="2_Dense_1024", normalized=True,
                prefix="", max_length=MAX_LENGTH, block_size=step, threads=torch.get_num_threads())
    identity = digest(spec)
    part_dir = root / "parts"
    part_dir.mkdir(exist_ok=True)
    ids_path = root / "doc_ids.json"
    partial = ids_path.with_suffix(".json.partial")
    records, all_ids, all_texts = [], set(), hashlib.sha256()
    cumulative = 0
    stream = None if limit_blocks else partial.open("w", encoding="utf-8")
    try:
        if stream:
            stream.write("[")
        for ids, texts in islice(blocks(corpus_rows(paths, step), step), limit_blocks):
            limits(root, started, torch)
            if not cumulative:
                small = embed(texts[:32])
                limits(root, started, torch)
            for key in ids:
                if key in all_ids:
                    raise ValueError("duplicate document ID")
                all_ids.add(key)
            for text in texts:
                all_texts.update(json.dumps(text, ensure_ascii=True).encode() + b"\n")
            path = part_dir / f"shard_{cumulative:08d}.npy"
            before = time.monotonic()
            vectors, record, existing = checkpoint(path, identity, ids, texts, embed)
            if not cumulative:
                cosine = agreement(small, vectors)
                np.testing.assert_array_equal(vectors, checkpoint(path, identity, ids, texts, None)[0])
                print("first block cosine", cosine, flush=True)
            if stream:
                stream.write((", " if cumulative else "") + ", ".join(map(json.dumps, ids)))
            cumulative += len(ids)
            if cumulative > row["count"]:
                raise ValueError("corpus contains more rows than the archive")
            records.append(record)
            use = limits(root, started, torch)
            torch.mps.empty_cache()
            print(name, cumulative, row["count"], "resumed" if existing else "encoded",
                  round(len(ids) / max(1e-9, time.monotonic() - before), 2), "rows/sec", use, flush=True)
        if limit_blocks:
            if not records:
                raise ValueError("smoke found no document blocks")
            print(name, "SMOKE", len(records), "blocks", flush=True)
            return
        if cumulative != row["count"]:
            raise ValueError("document count differs from the archive")
        stream.write("]\n")
    finally:
        if stream:
            stream.close()
    stamp_path = root / "manifest.json"
    final = dict(status="COMPLETE", spec=spec, rows=cumulative, ids_sha256=io.sha(partial),
                 texts_sha256=all_texts.hexdigest(), shards=records)
    if row.get("ids_sha256", final["ids_sha256"]) != final["ids_sha256"]:
        raise ValueError("ordered ID hash mismatch")
    if ids_path.exists():
        if io.sha(ids_path) != final["ids_sha256"]:
            raise ValueError("existing document ID file differs")
        partial.unlink()
    else:
        partial.replace(ids_path)
    if stamp_path.exists():
        if io.read(stamp_path) != final:
            raise ValueError("existing complete corpus manifest differs")
    else:
        io.write(stamp_path, final)
    print(name, "COMPLETE", cumulative, io.sha(stamp_path), flush=True)


def check():
    from tempfile import TemporaryDirectory

    import pyarrow as pa
    import pyarrow.parquet as pq

    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = root / "a.jsonl"
        source.write_text('{"_id":"10","title":" t ","text":" body  "}\n'
                          '{"_id":2,"text":null}\n{"_id":"1","text":" more "}\n')
        grouped = list(blocks(corpus_rows([source], 2), 2))
        assert grouped == [(["10", "2"], ["t body", ""]), (["1"], ["more"])]
        parquet = root / "b.parquet"
        pq.write_table(pa.table({"_id": ["3", "4"], "text": [" e ", "f"]}), parquet, row_group_size=1)
        assert count_rows([source, parquet]) == 5
        assert list(blocks(corpus_rows([source, parquet], 2), 2)) == [
            (["10", "2"], ["t body", ""]), (["1", "3"], ["more", "e"]), (["4"], ["f"])]
        path = root / "shard_00000000.npy"

        def fake(texts):
            return np.eye(len(texts), DIM, dtype=np.float32)

        ids, texts = grouped[0]
        x, _, resumed = checkpoint(path, "synthetic", ids, texts, fake)
        assert not resumed and agreement(fake(texts[:1]), x) == 1
        assert checkpoint(path, "synthetic", ids, texts, None)[2]
        for identity, keys in (("other", ids), ("synthetic", ids[::-1])):
            try:
                checkpoint(path, identity, keys, texts, None)
            except ValueError:
                pass
            else:
                raise AssertionError("checkpoint mismatch accepted")
        with path.open("ab") as stream:
            stream.write(b"corruption")
        try:
            checkpoint(path, "synthetic", ids, texts, None)
        except ValueError:
            pass
        else:
            raise AssertionError("corrupted checkpoint accepted")
    print("B1 synthetic order, formatting, storage and restart checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("download", "encode"):
        command = sub.add_parser(mode)
        command.add_argument("corpus")
        command.add_argument("--root", type=Path, default=ROOT)
        if mode == "encode":
            command.add_argument("--block-size", choices=(1024, 2048), type=int, default=1024)
            command.add_argument("--limit-blocks", choices=(1, 2), type=int)
    sub.add_parser("check")
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "check":
        check()
        return
    rows = pinned_corpora()
    if args.corpus not in rows:
        parser.error("corpus must be in the pinned roster")
    root = args.root / args.corpus
    root.mkdir(parents=True, exist_ok=True)
    with (args.root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "download":
            limits(root, time.monotonic())
            source_files(root, rows[args.corpus], fetch=True)
            print(args.corpus, "pinned corpus bytes verified", flush=True)
        else:
            priority = os.nice(0)
            if priority < 10:
                os.nice(10 - priority)
            encode(root, args.corpus, rows[args.corpus], args.block_size, args.limit_blocks)


if __name__ == "__main__":
    main()
