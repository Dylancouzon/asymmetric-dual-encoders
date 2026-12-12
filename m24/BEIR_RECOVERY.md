# BEIR-15 document reconstruction

December 12, 2026. This is a new descriptive comparison of the two unchanged models. The benchmark cannot select or confirm either model. The historical run, protected payloads, and paper stay closed. Only the document phase is eligible to run here. See [plan](RELEASE.md), [catalogue](beir_documents.json), [worker](beir_docs.py), and [numerical method](BEIR_EXACT.md).

## Scope and source checks

The M20 roster contains 15 tasks, 26 physical corpora, and 33,860,495 document rows. CQADupStack contributes one task. This roster excludes BioASQ, Robust04, TREC-NEWS, and Signal-1M. Regenerate the catalogue on a separate checkout with the original M20 manifests and no existing output. The catalogue pins public corpus objects only. Each count derives from the M20 float16 shard lengths. The old archive has no separate ID digest. Preserve source-file order and record a fresh ordered digest. No claim of bit identity with the archived CUDA index.

I checked local M15 FiQA and NQ IDs and vectors against the available hub manifest. All four file hashes matched. These matrices have 57,638 and 2,681,468 rows respectively. Before reusing either, verify every ordered ID against its pinned corpus and compare a stored-vector sample with this worker. Exclude the one-million-row MS MARCO subset. Other existing small matrices without complete ID bindings do not replace new encoding. Keep both query models on identical document vectors.

## Rehearsal on the private Studio

Use the isolated HF_HOME and Python 3.12 environment with the [pinned Stella files](transfer_pins.json). Use nice level 12. Run the script from the project root with the Studio Python. Never copy personal tokens. Set XDG_CACHE_HOME, TMPDIR, HOME and HF_HOME to the private workspace or its subdirectories. Use four BLAS threads. Run the following commands with a new private output path per block size.

```sh
nice -n 12 .teacher/bin/python -Bu m24/beir_docs.py check
nice -n 12 .teacher/bin/python -Bu m24/beir_docs.py download scifact --root work/m24/b1
nice -n 12 .teacher/bin/python -Bu m24/beir_docs.py encode scifact --root work/m24/b1 --limit-blocks 1
nice -n 12 .teacher/bin/python -Bu m24/beir_docs.py encode scifact --root work/m24/b1 --limit-blocks 2
```

Repeat with a separate root and add the encode option `--block-size 2048`. Omit the limit for complete corpus recovery. Each invocation checks the pinned files and existing checkpoints. A guard failure stops the run. Check the logs and account for partial shards before restarting. The worker limits each invocation to 12 hours.

The final source hash starts with e992a25b. The second SciFact blocks ran at 54.77 and 54.20 documents per second for 1,024 and 2,048 documents. Both runs verified and resumed their first blocks. The minimum cosine for the independent 32-row check was 0.99999988. Driver allocations after the second block were 13.01 and 18.01 GiB. Use the smaller block. Earlier disposable smoke work used source c7e794ad and separate paths. Discard those checkpoints. Timings vary with document length. Recovering the full archive will take days.

## Review scope

The numerical helper passed five synthetic tests against independent rankings. No evaluation execution follows from this. A full paired executor still needs review, pinned fresh query and judgment sources, the original self-ID rules, expected counts, independent metric checks, complete provenance and a separate reporting decision. No partial mean.

## Ordering proof and first batch

After the two worker reviews, I located independent historical order hashes outside the archive manifest. The [order check](beir_order.py) extracts only document digests from results/m20_corpus_pins.json for 22 corpora and results/eval_manifest.json for the other four. It uses the original JSON list encoding in m7src/hashing.py. Regenerate the [digest list](beir_order.json) with the prepare command in a clean copy. Each [batch](beir_batch.sh) checks the pinned file bytes, full ordered ID digest, and formatted-text digest before it starts the encoder. A mismatch stops the batch. Both hashes matched on all 5,183 SciFact rows. Do not use the optional ID check inside the encoder as an independent historical comparison.

On December 12 at 12:37 UTC one low-priority worker resumed the 1,024-row SciFact checkpoints. The first batch queues 19 physical corpora and 1,577,154 documents. It stops at the first failure or a pause marker between corpora. The Studio log is work/m24/b1/batch1.log. Use only completed manifests. The first batch excludes FiQA, NQ, FEVER, DBpedia-entity, MS MARCO, HotpotQA, and Climate-FEVER. No scoring has started. The M7 access trail records the document-only rehearsal after access and the planned batch before execution. The local process IDs identify the audit writer.

## Independent checks

I compared both worker reviewers' reported paths with the allowlist. Context and Papers independently approved bounded document recovery. Both flagged the missing historical alignment proof, addressed by the additional manifest comparison above. Neither opened any labels or queries. Both read the shared and project guidance, instructions-m24.md, m24/{RELEASE.md,beir_docs.py,beir_pins.py,beir_documents.json,transfer_docs.py,transfer_pins.json}, m7src/{teacher,encoders}.py, m20/{STATUS,FINDINGS,REGISTRATION}.md, m20/beir15_registry.json, m15src/common.py, and results/m20_archive_manifest.json. The two reviews cover the worker and source inventory. They do not certify later orchestration or the numerical executor.

## B1 throughput check, December 12, 2026

Pause after WordPress using the existing marker. Profile one worker inside the same resource guards. Keep B1 float32 arithmetic, 512-token limit, model, sort order and storage. Test 4,096, 8,192 and 16,384 padded tokens per forward pass on the first 256 and 512 WordPress documents. Reverse order for a second pass. Warm each size before measuring. Verify output agreement and float16 storage against the existing B1 shard. No checkpoint writes. Cap three minutes. Require a repeatable 10% throughput gain at both sizes and exact stored equality before considering a batch change. Otherwise keep the original worker. No change to evaluation.

## B1 cache verification, December 12, 2026

Check the two M15 candidate caches locally. Read only the pinned NQ and FiQA document files, cached ordered IDs, vector matrices and metadata. Check the exact ordered ID and formatted text digests against the B1 historical pins, each row ID against the cached order, file hashes, full matrix shape, dtype and norms. Compare 256 evenly spaced rows per corpus including both endpoints against an independent encode on the local M5 Pro with the same pinned B1 worker settings. Require minimum normalized cosine above 0.999 on each corpus. Check saved receipts against the same pins. Cap five minutes. Retain the original cache paths and record the mixed hardware provenance. A successful sample supports reuse for the three-model descriptive comparison subject to independent review. It cannot certify every vector or establish bit identity. No new full matrix, queries or relevance data.

### Throughput results

The Studio reported Apple M5 Ultra, 30 CPU cores, 64 GPU cores and 256 GiB of unified memory. Ten AGX device utilization readings during WordPress encoding ranged from 97% to 99%. This measures busy time. It cannot establish peak arithmetic efficiency. Qdrant receives no writes in this phase. The teacher batches by padded tokens, and B1 writes 1,024 vectors per checkpoint.

Run [beir_rate.py](beir_rate.py) under the same Studio environment and priority as B1 with the worker paused. The [raw timings](beir_rate.jsonl) include a warmup on 96 documents per budget. Divide twice the sample count by the sum of both elapsed times for each cell. The clock includes tokenization, forward pass, pooling, normalization and device transfer. It excludes file serialization.

| Documents | 4,096 tokens | 8,192 tokens | 16,384 tokens |
| --- | ---: | ---: | ---: |
| 256 | 71.22 docs/s | 69.37 docs/s | 63.59 docs/s |
| 512 | 72.19 docs/s | 72.34 docs/s | 66.69 docs/s |

Keep 8,192 tokens. Neither alternative met the throughput rule. The test sorted shorter lists than production. Even the control differed in float16 values on 35 of the 512 rows compared with the original 1,024-document block. Minimum cosine exceeded 0.9999998. No probe vectors entered the index. The Studio resumed the remaining four corpora at 14:49 UTC. Its first 15 completed corpora contained 608,459 of 33,860,495 rows. The corpus count alone overstates progress.

### Cache decision

[Both caches passed](beir_reuse.json). Use these exact matrices for the three encoders and skip 2,739,106 new document encodes, 8.09% of the roster by row count. NQ contributes 2,681,468 rows from the RTX 3080. FiQA contributes 57,638 rows from the prior M15 cache. Its original hardware is unspecified. All ordered IDs, text digests, matrix and ID hashes, and norm checks passed. Both 256-row samples reached minimum cosine 0.99999988 against fresh M5 Pro encodes. The unprojected pooler weights are unused as expected for the mean-pooled teacher. The scorer must verify the actual files it opens against this receipt. No claim about bitwise reproduction or proportional wall-time savings.

Run .venv-mac/bin/python -B m24/beir_reuse.py verify for receipt and manifest identity. For full verification use the same command without verify in a fresh checkout with the original cache files. Allow four BLAS threads. The original launch used an external 300-second subprocess timeout. The Studio test used an external 180-second timeout. The FiQA access log identifies the audit writer.

Context reviewed the cache verification method. Directions reviewed the method, final receipt and throughput test. Both found no essential blocker. I verified their read lists. Both read shared and repository guidance, instructions-m24.md, m24/{BEIR_RECOVERY.md,RELEASE.md,beir_reuse.py,beir_docs.py,beir_order.py,beir_order.json,beir_documents.json,transfer_pins.json} and work/m15/hub_vectors/manifest.json. Context also read m15src/{talk_package_vectors.py,talk_encode_nq.py}. Directions also read m24/{beir_rate.py,beir_rate.jsonl,beir_reuse.json} and m7src/teacher.py. Neither executed project code or accessed raw data.

## B2. MLX feasibility, December 12, 2026

Dylan requested a quick speed test on the Studio. Keep the existing B1 queue and checkpoints intact. Pause at the next corpus boundary, run exclusively under the B1 lock, and resume unchanged. Limit GPU testing to six minutes, including troubleshooting. Use an isolated MLX target, pinned Stella weights, the B1 tokenizer, the same length buckets, 8,192 tokens per batch and the same normalize-after-projection order. Read only nonreserved document prefixes from WordPress and SciDocs. No query, relevance or index writes.

Time float32 PyTorch MPS against float32 MLX, including both tokenization passes and materializing normalized float32 outputs. Add a separate MLX half-precision backbone diagnostic with float32 pooling and projection. Half precision is ineligible for B1. Warm each path on 64 rows. Test 256 and 512 documents twice per panel, reversing the order. Use total documents divided by total measured time. Require at least 20% speedup on each panel and size, minimum cosine above 0.999999 and worst coordinate error below 0.00002 versus paired float32 MPS on every sample before investing in a wider trial. Compare stored float16 rows and repeatability separately. Record all failures. This is a feasibility screen. No switch to a different backend without separate review.

### Precision follow-up before the second run

The first WordPress outputs with MLX float32 arrays differed more than those with half-precision weights. The Studio wheel exposes MLX_ENABLE_TF32. An [MLX report](https://github.com/ml-explore/mlx/issues/3860) describes reduced arithmetic precision on M5. Keep the default run and rerun the same script with MLX_ENABLE_TF32=0 set before import. Keep the B2 cutoffs. Check actual numerical differences and throughput, not just the tensor datatype. The original run had the variable unset. Retain both receipts. Keep the six-minute deadline from 14:58:15 UTC.

### Reproduction

Use the isolated Studio Python 3.12.12 environment and B1 variables. Install mlx 0.32.5 and mlx-metal 0.32.5 into a private target directory named .mlx-pilot/pkg using a disposable virtual environment. The teacher environment stays unchanged. Set PYTHONPATH to that target only. Run nice -n 12 .teacher/bin/python -Bu m24/beir_mlx.py in a separate process per setting. Capture stdout to a fresh JSONL file. Limit cumulative test time with an external timeout. Wait until the document worker has reached its pause marker. The verifier runs locally with .venv/bin/python m24/beir_mlx_check.py on the two saved receipts.

The original macOS 27 arm64 packages had these SHA-256 values.

| File in the MLX package | SHA-256 |
| --- | --- |
| core.cpython-312-darwin.so | f84ca1700de756a3abf3b5f8587915b47ae205beaf7ee36c8153782c784afbe1 |
| lib/libmlx.dylib | 0b8158bf29ecac60049f9163dda9537aab10d6fd8aa3d7614c646c3e6f810750 |
| lib/mlx.metallib | 5871f53317992c3c325c9079cecb9554bf4fe25c8060b1aa42ca847ddd8b747e |

The pilot reads the same safetensors and implements the 24 Stella layers directly in MLX. It uses the pinned tokenizer, identical prefix and truncation, and the same greedy token budget. Both paths return materialized CPU arrays. Timings exclude startup, loading, output checks and file writes. Each trial clears its device allocation cache after timing. Model parameters stay loaded. Each 256-document set is a prefix of its 512-document set. Repetitions on these prefixes test reproducibility and cannot estimate variability across a whole corpus.

### Conditional B2 production-size check

Only if strict MLX passes all B2 cells, use the second 1,024-document block of each corpus. These documents were outside the timed prefixes. Use one warm comparison per corpus, reversing order across corpora. Check whether fresh MPS reproduces the exact stored B1 shard. Compare MLX against both, including changed float16 coordinates, and report both timings. Use the same numerical and speed cutoffs. No production changes. Keep the original deadline.

### Process settings and observations

The first two receipts identify their script and device but omit the precision environment variable. The launch record below binds each setting to the SHA-256 of the exact JSONL copied from the Studio. The second process checked the environment before spawning the worker. The full-block program checks and records this variable itself. All runs used the private MLX directory, the original B1 seat on the Studio, and a subprocess deadline.

| Command after the B1 environment setup | Receipt SHA-256 |
| --- | --- |
| `env -u MLX_ENABLE_TF32 nice -n 12 .teacher/bin/python -Bu m24/beir_mlx.py` (variable absent in the original shell) | 45fd0409e87ff0de61366fdf676121143abfb45a7cb9179dd1cb3d456372d9f4 |
| `MLX_ENABLE_TF32=0 nice -n 12 .teacher/bin/python -Bu m24/beir_mlx.py` | 53c918e3e69bcef7772e979977ca9ab281781238d6c0dc065a6ad3f754c37bcb |

The [default run](beir_mlx_default.jsonl) gained 2.45× to 2.62× throughput for float32 tensors. It failed the precision test with a worst coordinate difference of 0.0008154 and minimum cosine of 0.9999713. The half-precision diagnostic was faster still, but also failed the numerical test. Exclude both.

The [strict run](beir_mlx_strict.jsonl) passed all four preliminary comparisons. The worst absolute error was 0.000001222. Minimum cosine was 0.999999999937. Reference hashes matched across processes, and repeated outputs for each method matched within each process. All rates measure documents per second. The speed ratios use the PyTorch control from the same process.

| Corpus | Rows | MPS | Strict MLX | Speed ratio |
| --- | ---: | ---: | ---: | ---: |
| WordPress | 256 | 69.14 | 85.36 | 1.235 |
| WordPress | 512 | 72.42 | 89.11 | 1.230 |
| SciDocs | 256 | 71.72 | 87.54 | 1.221 |
| SciDocs | 512 | 75.85 | 91.54 | 1.207 |

### Full-block results and decision

Run `MLX_ENABLE_TF32=0 nice -n 12 .teacher/bin/python -Bu m24/beir_mlx_block.py` with the same setup. The [receipt](beir_mlx_block.jsonl) matched the Studio file hash 519e4a1f33e5b91e3ecf32c31ae9651c3dc9ad55c59c61f7e02049b9eb4a595c. The fresh MPS encodes matched both stored B1 blocks byte for byte. Strict MLX passed both throughput and numerical screens on these separate documents.

| Second block, 1,024 rows | MPS docs/s | MLX docs/s | Time saved | Worst absolute difference | Changed float16 coordinates |
| --- | ---: | ---: | ---: | ---: | ---: |
| WordPress | 71.72 | 88.75 | 19.2% | 0.000001848 | 6,710 of 1,048,576 |
| SciDocs | 80.75 | 97.68 | 17.3% | 0.000000656 | 5,881 of 1,048,576 |

The minimum cosine across the full blocks was 0.999999999827. After float16 storage, 1,020 WordPress rows and 1,016 SciDocs rows had at least one changed value. Small changes can affect near ties. This trial tested no rankings or relevance judgments. One timed pair per full block cannot predict end-to-end speed across BEIR.

Keep the B1 worker and existing index unchanged. The queue resumed at Quora at 15:02:20 UTC. The next decision is whether a new backend merits a separate controlled run. First compare top-10 rankings and nDCG@10 with all three frozen query models on separate development corpora. Verify checkpoint and resume behavior, review the worker independently, and keep a separate index identity. Do not mix MLX blocks into a partially completed corpus.

Directions independently recomputed the four small timing comparisons, checked output hashes and reviewed the full-block method. No essential issues. The reviewer flagged that the first two headers omit the launch flag. The settings and hashes above preserve this distinction. I checked its read list. It read shared and repository guidance, instructions-m24.md, m24/{BEIR_RECOVERY.md,beir_mlx.py,beir_mlx_check.py,beir_mlx_default.jsonl,beir_mlx_strict.jsonl,beir_mlx_block.py,beir_docs.py,transfer_pins.json} and m7src/{teacher.py,encoders.py}. No project execution or raw inputs. The full-block receipt arrived after review. The main verifier checked its arithmetic and hashes.

## B1 second batch, December 12, 2026

The first Studio batch finished at 16:40:28 UTC. Its 19 complete corpora and two verified caches cover 4,316,260 of 33,860,495 rows. After an idle interval, schedule the remaining 29,544,235 documents in this order using the reviewed B1 worker. Use HotpotQA, MS MARCO, Climate-FEVER, FEVER, then DBpedia-entity. Keep the original PyTorch path, one low-priority worker, separate corpus checks, 12-hour limit per invocation, resource stops and verified restarts. The queue stops at the first failed command. The second log is work/m24/b1/batch2.log. No MLX, query files, judgments or scoring. The local access log records planned document-only work for the two applicable names.

### Studio released at the owner's request

On December 12 at 17:34:28 UTC I stopped the second batch after 22,528 HotpotQA rows. The SIGTERM in batch2.log was intentional. I verified all 22 shard checksums and offsets, confirmed both jobs exited and acquired the released worker lock. A pause marker remains in work/m24/b1. Keep this run stopped. The B1 directory occupied 4.9 GiB at the pause. Retain the 19 complete manifests, plus the verified local FiQA and NQ caches. The unfinished HotpotQA matrix cannot be scored. A different backend or host must start the corpus in a separate root.

These inputs cover 10 complete BEIR tasks by roster, including CQADupStack as one task. They cannot yield BEIR-15 or a fresh confirmation. No scoring, MLX or external compute. Both Windows hosts showed offline at the time of the pause.
