"""M15.1 (exploratory, 2026-12-11): does teacher anisotropy explain which lookup tables transfer,
and does centering help? Method and decision: `m15.1/PLAN.md`.

Reuses E8's tower code: same fit list, bag matrix, initial table, block-CG ridge (fp32, tol 1e-6,
as on the A100) and the frozen lambda each tower got from its dev sweep. Scores four of the six
public sets (SciFact, NFCorpus, ArguAna, SCIDOCS); TREC-COVID and FiQA are skipped for Mac time.

    m15_1_isotropy.py fitlist         build work/m15_1/fit_texts.json (see `build_fitlist`)
    m15_1_isotropy.py one <tower>     per-tower receipt -> work/m15_1/<tower>.json (one process)
    m15_1_isotropy.py all [towers..]  every tower, smallest first, resumable
    m15_1_isotropy.py assemble        results/m15_1_isotropy.json
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in ("m15src", "m8src", "m7src"):
    if str(REPO / p) not in sys.path:
        sys.path.insert(0, str(REPO / p))

SETS = ("scifact", "nfcorpus", "arguana", "scidocs")
OUT = REPO / "work" / "m15_1"
RESULT = REPO / "results" / "m15_1_isotropy.json"
# Smallest first, so partial runs still span the range. The arctic-embed-l-mean control is left
# out: it shares a checkpoint with arctic-embed-l. arctic-embed-m-v1 stopped at E8x dev.
ORDER = ("minilm-l6", "multi-qa-minilm-l6", "msmarco-minilm-l6", "minilm-l12", "bge-small-en-v1.5",
         "e5-small-v2", "gte-small", "arctic-embed-xs", "arctic-embed-s", "bge-base-en-v1.5",
         "bge-base-en-v1", "e5-base-v2", "e5-base-v1", "gte-base", "gte-base-en-v1.5",
         "arctic-embed-m-v1.5", "contriever", "contriever-msmarco", "tas-b", "stella-400M-v5",
         "bge-large-en-v1.5", "e5-large-v2", "gte-large", "gte-large-en-v1.5",
         "mxbai-embed-large-v1", "arctic-embed-l")


FIT = OUT / "fit_texts.json"
M7_LIST = ("11bd703b", "transfer/trainq_texts.json.gz",
           "1610f4f47e3d37ddfe81a4b524a30c421cd2ffa742e2b59a6456bf1f66838e2e")


def build_fitlist():
    """The registered 337,981-query list is not recoverable here (`m15/REPRODUCE_INPUTS.md`).
    Stand-in: M7's 349,934-query superset from git, minus every R1 hit (exact, near, contains)
    against the six and the dev forums only. The reserved four are never read, so their few
    overlaps stay in; no evaluation here touches them."""
    import gzip
    import hashlib
    import devsuite
    from decontam import exact_u64, query_grams, query_hits, short_whole_index
    blob = gzip.decompress(subprocess.run(["git", "cat-file", "blob", f"{M7_LIST[0]}:{M7_LIST[1]}"],
                                          cwd=REPO, check=True, capture_output=True).stdout)
    if hashlib.sha256(blob).hexdigest() != M7_LIST[2]:
        raise SystemExit("M7 superset hash mismatch")
    texts = json.loads(blob)
    prot = []
    for ds in ("scifact", "nfcorpus", "fiqa", "arguana", "scidocs", "trec-covid"):
        prot += list(json.loads((REPO / "results" / "frozen_eval" / f"{ds}.json").read_text())["queries"].values())
    for c in devsuite.COMPONENTS:
        prot += devsuite.load(c)[3]
    q_ex = set(int(exact_u64(q)) for q in prot)
    q_gram = np.unique(np.concatenate([query_grams(q) for q in prot]))
    whole = short_whole_index(prot)
    hits = [query_hits(t, q_ex, q_gram, whole) for t in texts]
    kept = [t for t, h in zip(texts, hits) if h is None]
    OUT.mkdir(parents=True, exist_ok=True)
    FIT.write_text(json.dumps(kept))
    man = {"source": M7_LIST, "n_source": len(texts), "n_protected_queries": len(prot),
           "screened_against": "six + dev (devsuite.COMPONENTS); reserved four not read",
           "hits": {k: hits.count(k) for k in ("exact", "near", "contains")}, "n_kept": len(kept),
           "sha256": hashlib.sha256(FIT.read_bytes()).hexdigest()}
    (OUT / "fit_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


def frozen_lambda(name):
    for f in ("m15_e8_frozen_lambdas.json", "m15_e8x_towers.json"):
        blob = json.loads((REPO / "results" / f).read_text())
        configs = blob.get("configs") or blob["frozen_lambdas"]["configs"]
        if name in configs:
            return float(configs[name]["lambda"])
    raise SystemExit(f"{name}: no frozen lambda")


def published(name):
    for f, key in (("m15_e8_towers.json", "configs"), ("m15_e8x_towers.json", "new_configs")):
        blob = json.loads((REPO / "results" / f).read_text())[key]
        if name in blob:
            r = blob[name]
            return {"table": r["six_table"], "ceiling": r["six_ceiling"],
                    "table_all6": r["six_table_macro_all6"],
                    "ceiling_all6": r["six_ceiling_macro_all6"]}
    return None


def unit(a):
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def spectrum(Y, mu, n=100_000, seed=0):
    """Participation ratio and top-PC share of the centered covariance (a random row sample)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Y), size=min(n, len(Y)), replace=False)
    Z = np.asarray(Y[np.sort(idx)], dtype=np.float64) - mu
    ev = np.clip(np.linalg.eigvalsh(Z.T @ Z / len(Z)), 0, None)[::-1]
    return {"participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum()),
            "pr_over_dim": float(ev.sum() ** 2 / (ev ** 2).sum() / len(ev)),
            "top1_share": float(ev[0] / ev.sum()), "top10_share": float(ev[:10].sum() / ev.sum())}


def fidelity(P, Y, mu):
    """P, Y unit rows. Raw cosine, centered cosine, and centered R^2 of the unit table vectors."""
    raw = np.sum(P * Y, 1)
    Pc, Yc = P - mu, Y - mu
    cen = np.sum(Pc * Yc, 1) / np.maximum(np.linalg.norm(Pc, axis=1) * np.linalg.norm(Yc, axis=1), 1e-12)
    r2 = 1 - np.sum((P - Y) ** 2) / np.sum(Yc ** 2)
    return {"raw_cos": float(raw.mean()), "centered_cos": float(cen.mean()), "centered_r2": float(r2)}


def score_corr(P, Y, D):
    """Mean over queries of the Pearson correlation, across documents, of table and teacher scores.
    Any query offset that adds the same score to every document cancels here."""
    out = []
    for lo in range(0, len(P), 256):
        a, b = P[lo:lo + 256] @ D.T, Y[lo:lo + 256] @ D.T
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        out.append(np.sum(a * b, 1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12))
    return float(np.concatenate(out).mean())


def hubness(Q, D, k=10):
    """Share of all top-k slots taken by the 1% of documents that appear most often."""
    from evalkit import topk_arrays
    bi, _ = topk_arrays(Q, D, k=k)
    counts = np.sort(np.bincount(bi.ravel(), minlength=len(D)))[::-1]
    top = max(1, len(D) // 100)
    return float(counts[:top].sum() / counts.sum())


def one(name):
    out_path = OUT / f"{name}.json"
    if out_path.exists():
        print(f"{name}: done", flush=True)
        return
    import torch
    import blockcg
    import e8_towers as E8
    import stage0_ridge as sr
    from common import load_public
    E8.fit_list = lambda: json.loads(FIT.read_text())   # the stand-in list, not E8's registered one
    import functools
    import teacher
    # 8,192-token batches: the default 32,768 runs out of MPS memory on 512-token documents under
    # the 0.7 watermark. Batch size is not part of the cache key and does not change the vectors.
    teacher.encode_cached = functools.partial(teacher.encode_cached, batch_tokens=8192)
    t0 = time.time()
    t = E8.Tower(name)
    lam = frozen_lambda(name)
    W, info = blockcg.block_cg_ridge(t.X, t.Y, t.W0, lam, device="cpu", dtype=torch.float32)
    solve = E8._gate(info, f"{name} m15.1 solve")
    print(f"  {name}: solved lambda={lam:g} in {solve.get('seconds', 0):.0f}s", flush=True)
    Y = unit(t.Y)
    mu = Y.mean(0)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(Y), size=20_000, replace=False))
    W_np = np.asarray(W.cpu() if hasattr(W, "cpu") else W, dtype=np.float32)
    P_fit = unit(np.asarray(t.X[idx] @ W_np))
    rec = {"name": name, "lambda": lam, "solve": solve, "dim": int(Y.shape[1]),
           "query_mean_sq_norm": float(mu @ mu), "query_spectrum": spectrum(Y, mu),
           "fit_fidelity": fidelity(P_fit, Y[idx], mu), "sets": {}, "published": published(name)}
    del P_fit
    for ds in SETS:
        data = load_public(ds)
        D = unit(t.docs(f"e8-six-{ds}-docs", data["doc_texts"]))
        Q = unit(t.ceiling_queries(f"e8-six-{ds}-q", data["q_texts"]))
        # Bag rows times the table: the fit's own mean pooling. QueryTable needs embedding_bag,
        # which MPS lacks; an empty query (no rows) would differ, and none of the four sets has one.
        P = unit(np.asarray(sr.bag_matrix(t.tok, data["q_texts"], t.pre, t.spec.vocab) @ W_np))
        mu_d = D.mean(0)
        Dc = unit(D - mu_d)
        args = (data["q_ids"], data["doc_ids"], data["qrels"])
        variants = {
            "teacher": (Q, D), "teacher_qcenter": (unit(Q - mu), D),
            "table": (P, D), "table_qcenter50": (unit(P - 0.5 * mu), D),
            "table_qcenter": (unit(P - mu), D),
            "teacher_bothcenter": (unit(Q - mu), Dc), "table_bothcenter": (unit(P - mu), Dc)}
        perq = {v: t.score(q, args[0], d, args[1], args[2]) for v, (q, d) in variants.items()}
        rec["sets"][ds] = {
            "n_queries": len(data["q_ids"]), "n_docs": len(D), "pins": data["pins"],
            "doc_mean_sq_norm": float(mu_d @ mu_d),
            "eval_fidelity": fidelity(P, Q, mu), "score_corr": score_corr(P, Q, D),
            "hub_share_teacher": hubness(Q, D), "hub_share_table": hubness(P, D),
            "hub_share_table_qcenter": hubness(unit(P - mu), D),
            "ndcg10": {v: float(np.mean(list(s.values()))) for v, s in perq.items()},
            "per_query": {v: [s[q] for q in data["q_ids"]] for v, s in perq.items()}}
        print(f"  {name} {ds}: " + " ".join(f"{v}={m:.4f}" for v, m in rec["sets"][ds]["ndcg10"].items()),
              flush=True)
    rec["doc_spectrum_scidocs"] = spectrum(D, mu_d)
    rec["seconds"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(out_path)
    print(f"{name}: wrote {out_path} ({rec['seconds']:.0f}s)", flush=True)


def run_all(names):
    for name in names or ORDER:
        env = {**os.environ, "M7_ENCODER": name}
        r = subprocess.run([sys.executable, __file__, "one", name], env=env)
        if r.returncode:
            print(f"{name}: FAILED rc={r.returncode}", flush=True)


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def assemble():
    rows = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json")) if not p.stem.startswith("fit_")}
    m4 = lambda r, v: float(np.mean([r["sets"][s]["ndcg10"][v] for s in SETS]))
    m4f = lambda r, k, f: float(np.mean([r["sets"][s][k][f] for s in SETS]))
    m4x = lambda r, k: float(np.mean([r["sets"][s][k] for s in SETS]))
    table = {}
    for n, r in rows.items():
        pub = r["published"]
        table[n] = {
            "dim": r["dim"], "lambda": r["lambda"],
            "teacher4": m4(r, "teacher"), "table4": m4(r, "table"),
            "table4_published": float(np.mean([pub["table"][s] for s in SETS])) if pub else None,
            "retention4": m4(r, "table") / m4(r, "teacher"),
            **{f"{v}4": m4(r, v) for v in ("teacher_qcenter", "table_qcenter50", "table_qcenter",
                                            "teacher_bothcenter", "table_bothcenter")},
            "query_mean_sq_norm": r["query_mean_sq_norm"],
            "doc_mean_sq_norm4": m4x(r, "doc_mean_sq_norm"),
            "query_pr_over_dim": r["query_spectrum"]["pr_over_dim"],
            "query_top1_share": r["query_spectrum"]["top1_share"],
            "fit_raw_cos": r["fit_fidelity"]["raw_cos"],
            "fit_centered_cos": r["fit_fidelity"]["centered_cos"],
            "fit_centered_r2": r["fit_fidelity"]["centered_r2"],
            "eval_raw_cos4": m4f(r, "eval_fidelity", "raw_cos"),
            "eval_centered_cos4": m4f(r, "eval_fidelity", "centered_cos"),
            "score_corr4": m4x(r, "score_corr"),
            "hub_share_teacher4": m4x(r, "hub_share_teacher"),
            "hub_share_table4": m4x(r, "hub_share_table")}
    names = sorted(table)
    col = lambda k: [table[n][k] for n in names]
    predictors = ("query_mean_sq_norm", "doc_mean_sq_norm4", "query_pr_over_dim", "query_top1_share",
                  "fit_raw_cos", "fit_centered_cos", "fit_centered_r2", "eval_raw_cos4",
                  "eval_centered_cos4", "score_corr4", "hub_share_table4", "teacher4",
                  "dim")
    corr = {p: {o: spearman(col(p), col(o)) for o in ("table4", "retention4")} for p in predictors}
    centering = {v: {"mean_delta_vs_table4": float(np.mean([table[n][f"{v}4"] - table[n]["table4"]
                                                             for n in names])),
                     "towers_improved": int(sum(table[n][f"{v}4"] > table[n]["table4"] for n in names))}
                 for v in ("table_qcenter50", "table_qcenter", "table_bothcenter")}
    gain = np.array([table[n]["table_qcenter4"] - table[n]["table4"] for n in names])
    boot = np.random.default_rng(0).choice(gain, size=(10_000, len(gain))).mean(1)
    centering["table_qcenter"].update({
        "median": float(np.median(gain)), "min": float(gain.min()), "max": float(gain.max()),
        "tower_bootstrap95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "spearman_gain_vs_query_mean_sq_norm": spearman(col("query_mean_sq_norm"), gain),
        "teacher_qcenter_mean_delta": float(np.mean([table[n]["teacher_qcenter4"] - table[n]["teacher4"] for n in names]))})
    gap = {n: table[n]["table4"] - table[n]["table4_published"] for n in names}
    vs_pub = np.array([table[n]["table_qcenter4"] - table[n]["table4_published"] for n in names])
    centering["table_qcenter"]["vs_published_table"] = {
        "mean": float(vs_pub.mean()), "towers_above": int((vs_pub > 0).sum()),
        "min": float(vs_pub.min()), "max": float(vs_pub.max())}
    centering["table_qcenter"]["spearman_teacher_vs_table"] = {
        "uncentered": spearman(col("teacher4"), col("table4")),
        "centered": spearman(col("teacher4"), col("table_qcenter4"))}
    repro = {"max_abs_table_gap": float(max(map(abs, gap.values()))),
             "towers_off_by_more_than_0.01": {n: round(g, 4) for n, g in gap.items() if abs(g) > 0.01}}
    blob = {"status": "EXPLORATORY", "milestone": "M15.1", "sets": list(SETS), "n_towers": len(names),
            "towers": table, "spearman_vs_outcome": corr, "centering_effect": centering, "reproduction": repro,
            "fit_manifest": json.loads((OUT / "fit_manifest.json").read_text()),
            "receipts": {n: str((OUT / f"{n}.json").relative_to(REPO)) for n in names}}
    RESULT.write_text(json.dumps(blob, indent=2))
    print(json.dumps({"n": len(names), "spearman": corr, "centering": centering}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fitlist":
        build_fitlist()
    elif cmd == "one":
        if os.environ.get("M7_ENCODER") != sys.argv[2]:
            raise SystemExit("set M7_ENCODER to the tower before running `one`")
        one(sys.argv[2])
    elif cmd == "all":
        run_all(sys.argv[2:])
    elif cmd == "assemble":
        assemble()
    else:
        raise SystemExit(__doc__)
