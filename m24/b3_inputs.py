"""Read the pinned public query and judgment inputs for the B3 descriptive run."""

import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen


PINS = Path(__file__).with_name("b3_pins.json")
PINS_SHA256 = "d0f54b40eecd2b508b965ed0501f547244544ef6fddab3c50e6519521b6b9f53"
QUERY_FILE = r"queries\.jsonl|queries/queries-\d{5}-of-\d{5}\.parquet"
JUDGMENT_FILE = r"test\.tsv|qrels/test\.jsonl|data/test-\d{5}-of-\d{5}\.parquet"


def pins():
    """Return the 21 physical corpora included in this incomplete BEIR roster."""
    raw = PINS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS_SHA256:
        raise ValueError("B3 pin file changed")
    rows = json.loads(raw)["corpora"]
    if len(rows) != 21 or sum(name.startswith("cqadup-") for name in rows) != 12:
        raise ValueError("unexpected B3 roster")
    return rows


def _verified(raw, asset):
    if len(raw) != asset["bytes"]:
        raise ValueError("input length differs from Hub metadata")
    if "sha256" in asset:
        digest = hashlib.sha256(raw).hexdigest()
        expected = asset["sha256"]
    else:
        digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        expected = asset["git_blob"]
    if digest != expected:
        raise ValueError("input hash differs from Hub metadata")
    return raw


def _payload(root, asset, path_pattern):
    file = asset["file"]
    if (not re.fullmatch(path_pattern, file) or not re.fullmatch(r"[a-f0-9]{40}", asset["revision"])
            or not re.fullmatch(r"(?:BeIR|mteb)/[a-z0-9-]+", asset["repo"])):
        raise ValueError("unapproved query or judgment object")
    path = root / file
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("input path points outside the B3 directory")
    if path.exists():
        return _verified(path.read_bytes(), asset)

    url = f'https://huggingface.co/datasets/{asset["repo"]}/resolve/{asset["revision"]}/{file}'
    with urlopen(url, timeout=45) as response:
        if urlsplit(response.geturl()).scheme != "https":
            raise ValueError("insecure input redirect")
        raw = _verified(response.read(asset["bytes"] + 1), asset)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return raw


def _rows(raw, filename, fields):
    if filename.endswith(".parquet"):
        import pyarrow
        import pyarrow.parquet as pq

        return pq.read_table(pyarrow.BufferReader(raw), columns=list(fields), use_threads=False).to_pylist()
    text = raw.decode("utf-8-sig")
    if filename.endswith(".tsv"):
        result = csv.DictReader(io.StringIO(text, newline=""), delimiter="\t")
        if tuple(result.fieldnames or ()) != fields:
            raise ValueError("unexpected TSV header")
        return list(result)
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def _identifier(value):
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError("invalid query or document ID")
    return str(value)


def _grade(value):
    try:
        grade = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid judgment score") from exc
    if not grade.is_finite() or grade != grade.to_integral_value():
        raise ValueError("judgment score must be an integer")
    return int(grade)


def _align(query_rows, label_rows, expected):
    if (len(query_rows) != expected["query_rows"] or len(label_rows) != expected["judgment_rows"]):
        raise ValueError("query or judgment file row count differs")
    queries = {}
    for row in query_rows:
        key, value = _identifier(row["_id"]), row["text"]
        if key in queries or not isinstance(value, str):
            raise ValueError("duplicate query ID or invalid query text")
        queries[key] = value
    judgments = {}
    for row in label_rows:
        if None in row:
            raise ValueError("unexpected judgment column")
        qid, did = _identifier(row["query-id"]), _identifier(row["corpus-id"])
        if qid not in queries:
            raise ValueError("judgment query ID missing from query file")
        grade = _grade(row["score"])
        if judgments.setdefault(qid, {}).setdefault(did, grade) != grade:
            raise ValueError("conflicting duplicate judgment")
    if len(judgments) != expected["queries"]:
        raise ValueError("judged query count differs")
    qids = [key for key in queries if key in judgments]
    texts = [queries[key] for key in qids]
    if not all(value.strip() for value in texts):
        raise ValueError("empty judged query")
    return qids, texts, {key: judgments[key] for key in qids}


def load(name, root: Path) -> tuple[list[str], list[str], dict[str, dict[str, int]]]:
    """Return all test-judged queries in source order with their original text and grades."""
    row = pins()[name]
    if row["split"] != "test":
        raise ValueError("unapproved split")
    query, label = row["queries"], row["judgments"]
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("corpus directory points outside the B3 root")
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    q = _payload(path, query, QUERY_FILE)
    y = _payload(path, label, JUDGMENT_FILE)
    return _align(_rows(q, query["file"], ("_id", "text")),
                  _rows(y, label["file"], ("query-id", "corpus-id", "score")), row["counts"])


def check():
    """Test synthetic parsing and integrity without a network or any benchmark files."""
    import tempfile
    import unittest

    class InputsTest(unittest.TestCase):
        def setUp(self):
            self.query_rows = [{"_id": "2", "text": " first  "}, {"_id": "unused", "text": "ignored"},
                               {"_id": "10", "text": "second"}]
            self.raw = b"query-id\tcorpus-id\tscore\n10\td3\t2\n2\td4\t0\n2\td5\t-1\n10\td3\t2\n"
            self.label_rows = _rows(self.raw, "test.tsv", ("query-id", "corpus-id", "score"))
            self.counts = dict(query_rows=3, judgment_rows=4, queries=2)

        def test_query_id_join(self):
            self.assertEqual(_align(self.query_rows, self.label_rows, self.counts),
                             (["2", "10"], [" first  ", "second"], {"2": {"d4": 0, "d5": -1}, "10": {"d3": 2}}))

        def test_invalid_judgments(self):
            for change in ({"score": "2.5"}, {"score": "1"}, {"query-id": "missing"}):
                rows = self.label_rows[:-1] + [dict(self.label_rows[-1], **change)]
                with self.assertRaises(ValueError):
                    _align(self.query_rows, rows, self.counts)
            with self.assertRaises(ValueError):
                _align(self.query_rows, self.label_rows[:-1], self.counts)

        def test_cached_bytes_and_exact_path(self):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "test.tsv").write_bytes(self.raw)
                blob = hashlib.sha1(f"blob {len(self.raw)}\0".encode() + self.raw).hexdigest()
                pinned = dict(file="test.tsv", bytes=len(self.raw), repo="BeIR/example", revision="0" * 40,
                              git_blob=blob)
                self.assertEqual(_payload(root, pinned, JUDGMENT_FILE), self.raw)
                with self.assertRaises(ValueError):
                    _payload(root, dict(pinned, git_blob="0" * 40), JUDGMENT_FILE)
                with self.assertRaises(ValueError):
                    _payload(root, dict(pinned, file="train.tsv"), JUDGMENT_FILE)

        def test_jsonl_scores_and_parquet_columns(self):
            import pyarrow as pa
            import pyarrow.parquet as pq

            data = b'{"query-id":"1","corpus-id":"2","score":1.0}\n'
            rows = _rows(data, "qrels/test.jsonl", ("query-id", "corpus-id", "score"))
            self.assertEqual(_grade(rows[0]["score"]), 1)
            query = {"_id": "1", "text": "first\u2028second"}
            data = json.dumps(query, ensure_ascii=False).encode() + b"\n"
            self.assertEqual(_rows(data, "queries.jsonl", ("_id", "text")), [query])
            target = pa.BufferOutputStream()
            pq.write_table(pa.table({"_id": ["1"], "title": ["unused"], "text": ["query"]}), target)
            rows = _rows(target.getvalue().to_pybytes(), "queries.parquet", ("_id", "text"))
            self.assertEqual(rows, [{"_id": "1", "text": "query"}])

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(InputsTest))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["check"]:
        raise SystemExit("Only the synthetic check is available as a command")
    check()
