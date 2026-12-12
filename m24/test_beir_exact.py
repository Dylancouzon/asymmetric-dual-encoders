"""Synthetic checks for the BEIR-15 numerical core."""

from fractions import Fraction
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from beir_exact import CORPORA, DEPTH, FORUMS, aggregate, ndcg, rank


def reference(queries, documents, qids, dids):
    indices = np.full((*queries.shape[:-1], DEPTH), -1)
    scores = np.full(indices.shape, -np.inf)
    for model, queries_for_model in enumerate(queries):
        for q, vector in enumerate(queries_for_model):
            rows = []
            for d, doc in enumerate(documents):
                if dids[d] != qids[q]:
                    score = sum(Fraction(float(x)) * Fraction(float(y))
                                for x, y in zip(vector, doc, strict=True))
                    rows.append((-float(score), dids[d], d))
            for i, (neg, _, d) in enumerate(sorted(rows)[:DEPTH]):
                indices[model, q, i] = d
                scores[model, q, i] = -neg
    return indices, scores


class ExactSearchTest(unittest.TestCase):
    def test_blocked_rank_matches_rational_reference(self):
        rng = np.random.default_rng(418)
        docs = rng.normal(size=(37, 17)).astype(np.float16) / 6
        docs[19] = docs[1]
        docs[31] = docs[1]
        q = (rng.normal(size=(2, 4, 17)) / 6).astype(np.float32)
        q[:, 1] = 0
        q[0, 0] = docs[7]
        doc_ids = [str(i) for i in rng.permutation(len(docs))]
        query_ids = [doc_ids[7], "tied", "extra", doc_ids[12]]
        expected = reference(q, docs, query_ids, doc_ids)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.npy"
            np.save(path, docs)
            docs = np.load(path, mmap_mode="r")
            for db, qb in ((1, 1), (7, 3), (100, 100)):
                actual = rank(q, docs, query_ids, doc_ids, doc_block=db, query_block=qb)
                np.testing.assert_array_equal(actual[0], expected[0])
                np.testing.assert_array_equal(actual[1], expected[1])
        self.assertNotIn(7, expected[0][0, 0])

    def test_near_ties_and_short_corpus(self):
        docs = np.tile(np.array([1.0, 2.0**-24, -1.0], dtype=np.float16), (12, 1))
        docs[-1, 1] = 2.0**-23
        q = np.array([[1.0, 2.0**-48, 1.0]], dtype=np.float32)
        dids = [str(i) for i in range(len(docs))]
        top, scores = rank(q, docs, ["0"], dids, doc_block=5)
        np.testing.assert_array_equal(top[0], [11, 1, 10, 2, 3, 4, 5, 6, 7, 8])
        self.assertGreater(scores[0, 0], scores[0, 1])
        short, score = rank(q, docs[:2], ["0"], dids[:2])
        np.testing.assert_array_equal(short[0], [1] + [-1] * 9)
        self.assertTrue(np.isneginf(score[0, 1:]).all())

    def test_grade_policy_and_self_in_ideal(self):
        q = np.ones((2, 3, 1), dtype=np.float32)
        docs = np.array([[0.8], [0.7], [0.6]], dtype=np.float16)
        qids = ["a", "zeros", "negative"]
        dids = ["a", "b", "c"]
        top, _ = rank(q, docs, qids, dids)
        labels = {"a": {"a": 4, "b": 2, "c": 3}, "zeros": {"c": 0}, "negative": {"b": -1}}
        dcg = 2 + 3 / math.log2(3)
        ideal = 4 + 3 / math.log2(3) + 2 / math.log2(4)
        np.testing.assert_allclose(ndcg(top, qids, dids, labels), [[dcg / ideal, 0, 0]] * 2,
                                   atol=1e-15, rtol=0)
        invalid = top.copy()
        invalid[0, 0, 0] = -1
        with self.assertRaises(ValueError):
            ndcg(invalid, qids, dids, labels)
        with self.assertRaises(ValueError):
            ndcg(top, qids, dids, dict(labels, zeros={"missing": 1}))
        with self.assertRaises(ValueError):
            ndcg(top, qids, dids, {"a": labels["a"]})

    def test_rank_rejects_invalid_inputs(self):
        q = np.ones((1, 1), dtype=np.float32)
        docs = np.ones((2, 1), dtype=np.float16)
        with self.assertRaises(ValueError):
            rank(q, docs, ["a"], ["b", "b"])
        with self.assertRaises(ValueError):
            rank(q, docs.astype(np.float32), ["a"], ["b", "c"])
        with self.assertRaises(ValueError):
            rank(q * np.nan, docs, ["a"], ["b", "c"])
        with self.assertRaises(ValueError):
            rank(q, docs * 3, ["a"], ["b", "c"])


class AggregateTest(unittest.TestCase):
    def test_equal_forum_and_dataset_means(self):
        self.assertEqual(len(CORPORA), 26)
        rows = {k: {"v1": {"1": 0.3}, "v2": {"1": 0.3}} for k in CORPORA}
        rows[FORUMS[0]] = {
            "v1": {str(i): 0.0 for i in range(50)},
            "v2": {str(i): 0.6 for i in reversed(range(50))},
        }
        rows["scifact"]["v2"]["1"] = 0.6
        counts = {k: len(r["v1"]) for k, r in rows.items()}
        out = aggregate(rows, counts)
        self.assertEqual(len(out["datasets"]), 15)
        self.assertAlmostEqual(out["datasets"]["cqadupstack"]["delta"], 0.6 / 12)
        self.assertAlmostEqual(out["mean"]["delta"], (0.3 + 0.6 / 12) / 15)
        self.assertEqual(out["per_corpus"][FORUMS[0]]["n"], 50)
        with self.assertRaises(ValueError):
            aggregate({k: v for k, v in rows.items() if k != FORUMS[-1]}, counts)
        with self.assertRaises(ValueError):
            aggregate(dict(rows, scifact={"v1": {"1": 0.3}, "v2": {"wrong": 0.3}}), counts)
        with self.assertRaises(ValueError):
            aggregate(rows, dict(counts, scifact=2))
        with self.assertRaises(ValueError):
            aggregate(dict(rows, scifact={"v1": {"1": 0.3}, "v2": {"1": math.nan}}), counts)


if __name__ == "__main__":
    unittest.main()
