# Warm local deployment screen

December 12, 2026. Use this screen only after verifying the packed model and coordinating an idle timing window. Run one candidate per window. Retain every completed cell. A single run tests engineering risk. It cannot establish stable tails or a low-memory release claim.

```sh
sh work/m27/run 15 m27/bench.py synthetic
sh work/m27/run 180 m27/bench.py lite
```

Replace `lite` with `hybrid`, `small`, `codes`, `tiny`, `joint`, `add`, `lean`, or `plus` for a separate comparison. Each candidate requires a KINDS entry in packed.py and its own arm under the same name in `m27/packed.json` from dev.evaluate. Supply the tested package under `work/m27/packed/` with its named binary, tokenizer.json, encoder.dylib, and manifest.json. The disk inventory counts those four files. The V1 inventory counts its tokenizer and weights. Both exclude Python, dependencies, and development files.

1. Reuse B4's checked 512 normal and 204 long texts. Start one fresh Python process for released FastEmbed V1 and another for the selected adapter. Each launch, including the service worker, requires median CPU idle of at least 85% over five one-second probes. Stop and preserve the private log if it fails.
2. Start measurement after imports and input loading. Time creation and first call, then the normal panel twice and the original 13,509 development queries. After measuring those streams, verify the two long inputs separately by task. Check repeat hashes and all six task vector digests against the exact quality receipt before starting the service. Each model must return float32 vectors of length 1,024. Report process RSS, peak RSS, macOS physical footprint, and process disk-read bytes. Added RSS subtracts each fresh process baseline. Extra RSS compares these increments. Package hashing and imports can warm files. This screen uses no cache flushing or uncached stress.
3. Use the unmodified native_timing.main with the B4 measurement hook. A temporary copy of the existing graph serves loopback requests. The worker rechecks both panels before changing the shuffle seed to 20261213. Keep the B4 query path and shared gRPC connection, ef 256, fourfold oversampling, rescoring, no payloads, and returned IDs and scores. Time encoding through response extraction for both models, one and four callers, and 10 and 100 hits. Four shuffled passes give 22,912 measured requests. Keep request p50 and p95 in milliseconds, encoding p50 and p95, and paired percentage changes for each cell. Check exact shuffles and strictly increasing timestamps. No relevance measurement uses this graph.
4. Inspect every cell against the working 10% median overhead screen and inspect p95 separately. Compare incremental RSS against 50,000,000 bytes. Report first-use, long, and concurrent risks even if normal medians pass. One fresh process per model and one service trial reduce cost relative to B4. This screen cannot quantify between-run variance.

The runner creates a fresh `work/m27/bench_MODEL_TIMESTAMP` directory for private memory records, idle probes, orders, and timestamps. It writes `m27/bench_MODEL.json` exclusively on success. A partial attempt remains private. It redirects the sampler away from M24, skips B4's own file writers, and caps each child at 90 seconds within the outer budget.

Synthetic checks cover timing arithmetic for all models, invalid order and timestamp rejection, destination guards, startup arithmetic, and quality digest rejection. These checks use no project model, benchmark input, or service.

## Separate background-load diagnostic

The first lean attempt stopped before model loading. Its five idle samples were 81.6%, 81.5%, 82.1%, 79.6%, and 80.6%. A second independent check gave 82.4%, 81.6%, 80.7%, 82.0%, and 82.4%. Leave other running applications alone. Retain the 85% gate for the original trial. No timing or model observation preceded this amendment.

Measure a separate pair of runs under ordinary laptop background activity. Use the same events, panels, measurement windows, caller counts, and matched graph. Record all three sets of CPU observations. Stop below 70% median idle or on any integrity failure. Label results as diagnostic even if the CPU becomes idle. Use sh m27/run 180 m27/ambient.py lean and then joint. These measurements cannot clear the original gate. Rerun bench.py under its original conditions before making deployment claims.
