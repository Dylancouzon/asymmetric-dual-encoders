"""Paired FastEmbed requests to a temporary copy of the existing M15 FiQA index."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from urllib.request import urlopen

import numpy as np
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from safetensors.numpy import save_file

import shared as s
from fold import inputs, calibrate, fold
from lexical import postings
from evalkit import per_query_ndcg
from e16_quantization_pilot import free_port, snapshot

DEST = Path("m24/check_graph.json")
STORAGE = Path("work/m15/e16-quantization-pilot/storage")
BINARY = Path("work/m15/qdrant/qdrant").resolve()
NAME = "e16-fiqa-fixed-binary"


def start(tmp):
    shutil.copytree(STORAGE, tmp / "storage")
    http, grpc = free_port(), free_port()
    while grpc == http:
        grpc = free_port()
    env = dict(os.environ, QDRANT__STORAGE__STORAGE_PATH=str(tmp / "storage"),
               QDRANT__TELEMETRY_DISABLED="true", QDRANT__SERVICE__HOST="127.0.0.1",
               QDRANT__SERVICE__HTTP_PORT=str(http), QDRANT__SERVICE__GRPC_PORT=str(grpc))
    with (tmp / "qdrant.log").open("w") as log:
        proc = subprocess.Popen([str(BINARY)], cwd=tmp, env=env, stdout=log, stderr=log)
    try:
        for _ in range(100):
            if proc.poll() is not None:
                break
            try:
                with urlopen(f"http://127.0.0.1:{http}/readyz", timeout=1):
                    return proc, QdrantClient(host="127.0.0.1", port=http, grpc_port=grpc,
                                              prefer_grpc=True, timeout=20)
            except OSError:
                time.sleep(.2)
        raise RuntimeError((tmp / "qdrant.log").read_text()[-1400:])
    except BaseException:
        proc.terminate()
        proc.wait(timeout=15)
        raise


def evaluate(client, encoders, data, docs):
    before = snapshot(client, NAME)
    assert before["indexed_vectors"] == before["points"] == len(docs)
    exact = models.SearchParams(exact=True, quantization=models.QuantizationSearchParams(ignore=True))
    params = models.SearchParams(hnsw_ef=64, quantization=models.QuantizationSearchParams(
        ignore=False, rescore=True, oversampling=2.0))
    rng = np.random.default_rng(20261211)
    latencies = {k: [] for k in encoders}
    rankings = {k: {} for k in encoders}
    qids, doc_ids = data["q_ids"], data["doc_ids"]

    def request(key, i, options):
        start_time = time.perf_counter_ns()
        vector = next(encoders[key].query_embed(data["q_texts"][i]))
        result = client.query_points(NAME, query=vector.tolist(), using="dense", limit=11,
                                     with_payload=False, with_vectors=False, search_params=options)
        ids = [int(p.id) for p in result.points if doc_ids[int(p.id)] != qids[i]][:10]
        return ids, (time.perf_counter_ns() - start_time) / 1e6, vector

    for key in encoders:
        for i in rng.choice(len(qids), 16, replace=False):
            ids, _, v = request(key, i, exact)
            expected = [j for j in np.argsort(-(docs @ v))[:11] if doc_ids[j] != qids[i]][:10]
            assert set(ids) == set(expected)
        for i in range(50):
            request(key, i, params)
    for repeat in range(3):
        for i in rng.permutation(len(qids)):
            for key in rng.permutation(list(encoders)):
                ids, ms, _ = request(key, i, params)
                latencies[key].append(ms)
                if repeat == 0:
                    rankings[key][qids[i]] = {doc_ids[j]: 10. - r for r, j in enumerate(ids)}
    assert before == snapshot(client, NAME)
    record = {"points": before["points"], "n": len(qids), "passes": 3, "ef": 64,
              "oversampling": 2, "binary_rescore": True, "source": str(STORAGE),
              "script_sha": s.sha_file(__file__), "qdrant_sha": s.sha_file(BINARY),
              "fastembed": "523b86d6532c02ef60631d4936533ba02c455d6f"}
    scores = {}
    for key in encoders:
        scores_by_id = per_query_ndcg(rankings[key], data["qrels"])
        scores[key] = np.array([scores_by_id.get(q, 0.) for q in qids])
        record[key] = dict(ndcg10=float(scores[key].mean()),
                           p50_ms=float(np.median(latencies[key])),
                           p95_ms=float(np.percentile(latencies[key],95)))
    delta = scores["folded"] - scores["v1"]
    boot = delta[rng.integers(0, len(delta), (5000,len(delta)))].mean(1)
    record.update(delta=float(delta.mean()), paired95=np.quantile(boot,[.025,.975]).tolist())
    return record


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    data, docs = inputs("fiqa")
    rows, idf, _ = postings(s.enc, data["doc_texts"], docs)
    adapted, _ = fold(s.enc, rows * idf[:, None], calibrate())
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        scale = np.maximum(abs(adapted.rows).max(1), 1e-12) / 127
        codes = np.rint(adapted.rows / scale[:,None]).clip(-127,127).astype("int8")
        shutil.copyfile(s.snap/"tokenizer.json", tmp/"tokenizer.json")
        save_file({"embeddings": codes, "weights": scale}, str(tmp/"model.safetensors"))
        encoders = {k: TextEmbedding("Qdrant/constella-zero", specific_model_path=str(p),
                                     local_files_only=True) for k,p in [("v1",s.snap),("folded",tmp)]}
        proc, client = start(tmp)
        try:
            report = evaluate(client, encoders, data, docs)
        finally:
            client.close()
            proc.terminate()
            proc.wait(timeout=15)
    print(report)
    DEST.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
