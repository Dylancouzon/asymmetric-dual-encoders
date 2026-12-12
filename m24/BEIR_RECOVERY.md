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
