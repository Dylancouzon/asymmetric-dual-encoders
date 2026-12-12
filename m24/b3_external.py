"""Pinned, opt-in external retrieval panels for B3.

Data is downloaded only when ``load`` or ``hashes`` is explicitly called. Every
input is fetched from an immutable Hugging Face revision and verified before
parsing. The loader returns independent query/document ID namespaces.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator


PINS = Path(__file__).with_name("b3_external_pins.json")
DATASET_NAMES = (
    "recare_rat2rev_en",
    "recare_rev2rev_en",
    "aila_statutes",
    "aila_casedocs",
    "finqa",
    "humaneval",
    "nevir",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_blob_sha1(path: Path) -> str:
    digest = hashlib.sha1()
    digest.update(b"blob " + str(path.stat().st_size).encode("ascii") + b"\0")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _registry() -> dict[str, Any]:
    data = json.loads(PINS.read_text(encoding="utf-8"))
    if data.get("format_version") != 1 or set(data["datasets"]) != set(DATASET_NAMES):
        raise ValueError("external dataset registry does not match the loader")
    return data["datasets"]


def _files(name: str, root: Path) -> dict[str, Path]:
    try:
        spec = _registry()[name]
    except KeyError as exc:
        raise ValueError(f"unknown external panel: {name}") from exc

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("install huggingface_hub to fetch the pinned public panels") from exc

    root = Path(root).expanduser().resolve()
    repo_key = spec["repo"].replace("/", "--") + "-" + spec["revision"][:12]
    local_dir = root / "b3_external_downloads" / repo_key
    local_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for filename, pin in spec["files"].items():
        downloaded = hf_hub_download(
            repo_id=spec["repo"],
            filename=filename,
            revision=spec["revision"],
            repo_type="dataset",
            token=False,
            local_dir=str(local_dir),
        )
        path = Path(downloaded).resolve()
        if not path.is_file() or path.stat().st_size != pin["size"]:
            raise ValueError(f"pinned input size mismatch: {name}/{filename}")
        if "sha256" in pin:
            if _sha256_file(path) != pin["sha256"]:
                raise ValueError(f"pinned input SHA-256 mismatch: {name}/{filename}")
        else:
            if _git_blob_sha1(path) != pin["git_blob_sha1"]:
                raise ValueError(f"pinned input Git blob mismatch: {name}/{filename}")
        paths[filename] = path
    return paths


def hashes(name: str, root: Path) -> dict[str, str]:
    """Fetch and verify a panel's inputs, returning SHA-256 by repository path."""
    return {
        filename: _sha256_file(path)
        for filename, path in _files(name, root).items()
    }


def _records(path: Path) -> Iterator[dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError(f"expected JSON object rows in {path.name}")
                    yield row
        return
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("install pyarrow to read the pinned Parquet panels") from exc
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=4096, use_threads=False):
            yield from batch.to_pylist()
        return
    raise ValueError(f"unsupported pinned input format: {path.name}")


def _field(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in row:
            return row[name]
    raise ValueError(f"missing expected field; tried {', '.join(names)}")


def _identifier(value: Any, label: str) -> str:
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError(f"invalid {label}")
    return str(value)


def _query_rows(path: Path, prefix: str) -> tuple[list[str], list[str], dict[str, str]]:
    ids: list[str] = []
    texts: list[str] = []
    raw_to_public: dict[str, str] = {}
    for row in _records(path):
        raw_id = _identifier(_field(row, "id", "_id", "query-id", "query_id", "qid"), "query ID")
        text = _field(row, "text", "query", "query_text")
        if not isinstance(text, str) or not text:
            raise ValueError(f"empty or invalid query text for {raw_id}")
        if raw_id in raw_to_public:
            raise ValueError(f"duplicate query ID: {raw_id}")
        public_id = prefix + raw_id
        raw_to_public[raw_id] = public_id
        ids.append(public_id)
        texts.append(text)
    return ids, texts, raw_to_public


def _corpus_rows(path: Path, prefix: str) -> tuple[list[str], list[str], dict[str, str]]:
    ids: list[str] = []
    texts: list[str] = []
    raw_to_public: dict[str, str] = {}
    for row in _records(path):
        raw_id = _identifier(_field(row, "id", "_id", "corpus-id", "corpus_id", "doc_id"), "document ID")
        body = _field(row, "text", "contents", "document", "body")
        title = row.get("title")
        if not isinstance(body, str) or (title is not None and not isinstance(title, str)):
            raise ValueError(f"invalid document text for {raw_id}")
        if raw_id in raw_to_public:
            raise ValueError(f"duplicate document ID: {raw_id}")
        # Match the project's title/body preparation while preserving both source fields.
        text = f"{title} {body}" if title else body
        public_id = prefix + raw_id
        raw_to_public[raw_id] = public_id
        ids.append(public_id)
        texts.append(text)
    return ids, texts, raw_to_public


def _qrels(
    path: Path,
    query_ids: dict[str, str],
    document_ids: dict[str, str],
) -> dict[str, dict[str, int]]:
    judgments: dict[str, dict[str, int]] = {}
    for row in _records(path):
        raw_qid = _identifier(_field(row, "query-id", "query_id", "qid"), "qrel query ID")
        raw_did = _identifier(_field(row, "corpus-id", "corpus_id", "doc_id", "document_id"), "qrel document ID")
        if raw_qid not in query_ids or raw_did not in document_ids:
            raise ValueError(f"qrel references a query or document outside the pinned panel: {raw_qid}/{raw_did}")
        grade_raw = _field(row, "score", "relevance", "label", "rel")
        if isinstance(grade_raw, bool):
            raise ValueError("boolean qrel grade is invalid")
        grade = int(grade_raw)
        if grade < 0 or float(grade_raw) != grade:
            raise ValueError("qrel grade must be a nonnegative integer")
        qid, did = query_ids[raw_qid], document_ids[raw_did]
        if did in judgments.setdefault(qid, {}):
            raise ValueError(f"duplicate qrel: {qid}/{did}")
        judgments[qid][did] = grade
    if not judgments:
        raise ValueError("pinned panel has no judgments")
    return judgments


def _standard_panel(name: str, spec: dict[str, Any], paths: dict[str, Path]):
    fmt = spec["format"]
    if fmt == "jsonl":
        corpus_path = next(path for filename, path in paths.items() if "corpus" in filename)
        queries_path = next(path for filename, path in paths.items() if "queries" in filename)
        qrels_path = next(path for filename, path in paths.items() if "qrels" in filename)
    elif fmt == "parquet":
        corpus_path = next(path for filename, path in paths.items() if filename.startswith("corpus/"))
        queries_path = next(path for filename, path in paths.items() if filename.startswith("queries/"))
        qrels_path = next(path for filename, path in paths.items() if filename.startswith("qrels/"))
    else:
        raise ValueError(f"unsupported panel format: {fmt}")

    docs, document_texts, raw_doc_ids = _corpus_rows(corpus_path, spec["document_prefix"])
    query_ids, query_texts, raw_query_ids = _query_rows(queries_path, spec["query_prefix"])
    judgments = _qrels(qrels_path, raw_query_ids, raw_doc_ids)

    # ReCaRe's query files include multiple splits; only qids with test qrels are returned.
    test_query_ids = set(judgments)
    keep = [i for i, qid in enumerate(query_ids) if qid in test_query_ids]
    query_ids = [query_ids[i] for i in keep]
    query_texts = [query_texts[i] for i in keep]
    if set(query_ids) != test_query_ids:
        raise ValueError("test qrels and query rows do not match")
    expected_docs = spec.get("expected_corpus_docs")
    expected_queries = spec.get("expected_test_queries")
    expected_qrels = spec.get("expected_test_qrels")
    if expected_docs is not None and len(docs) != expected_docs:
        raise ValueError(f"unexpected document count for {name}: {len(docs)}")
    if expected_queries is not None and len(query_ids) != expected_queries:
        raise ValueError(f"unexpected test query count for {name}: {len(query_ids)}")
    if expected_qrels is not None and sum(map(len, judgments.values())) != expected_qrels:
        raise ValueError(f"unexpected qrel count for {name}")
    return docs, document_texts, query_ids, query_texts, judgments


def _nevir_panel(spec: dict[str, Any], path: Path):
    docs: list[str] = []
    document_texts: list[str] = []
    query_ids: list[str] = []
    query_texts: list[str] = []
    judgments: dict[str, dict[str, int]] = {}
    seen_pairs: set[str] = set()
    for row in _records(path):
        pair_id = _identifier(_field(row, "id"), "NevIR pair ID")
        if pair_id in seen_pairs:
            raise ValueError(f"duplicate NevIR pair ID: {pair_id}")
        seen_pairs.add(pair_id)
        q1 = _field(row, "q1")
        q2 = _field(row, "q2")
        d1 = _field(row, "doc1")
        d2 = _field(row, "doc2")
        if not all(isinstance(value, str) and value for value in (q1, q2, d1, d2)):
            raise ValueError(f"empty or invalid NevIR pair: {pair_id}")
        qid1 = spec["query_prefix"] + pair_id + ":q1"
        qid2 = spec["query_prefix"] + pair_id + ":q2"
        did1 = spec["document_prefix"] + pair_id + ":d1"
        did2 = spec["document_prefix"] + pair_id + ":d2"
        query_ids.extend((qid1, qid2))
        query_texts.extend((q1, q2))
        docs.extend((did1, did2))
        document_texts.extend((d1, d2))
        judgments[qid1] = {did1: 1}
        judgments[qid2] = {did2: 1}
    if not seen_pairs:
        raise ValueError("NevIR test split is empty")
    expected_pairs = spec.get("expected_test_pairs")
    if expected_pairs is not None and len(seen_pairs) != expected_pairs:
        raise ValueError("unexpected NevIR test pair count")
    return docs, document_texts, query_ids, query_texts, judgments


def load(name: str, root: Path) -> tuple[list[str], list[str], list[str], list[str], dict[str, dict[str, int]]]:
    """Load one pinned panel as ``doc_ids, documents, qids, queries, judgments``.

    Query IDs start with ``q:`` and document IDs with ``d:``. ReCaRe's English
    corpus uses the same document IDs across both query tasks. AILA's query IDs
    and text are shared because the two RTEB tasks use the same source queries.
    NevIR qids encode their pair cluster as ``q:nevir:<pair-id>:q1/q2``.
    """
    specs = _registry()
    if name not in specs:
        raise ValueError(f"unknown external panel: {name}")
    paths = _files(name, Path(root))
    spec = specs[name]
    if spec["format"] == "nevir_pairs_jsonl":
        return _nevir_panel(spec, next(iter(paths.values())))
    return _standard_panel(name, spec, paths)
