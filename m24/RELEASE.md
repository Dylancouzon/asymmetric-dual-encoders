# Constella Zero V2 release preparation

Dylan requested release engineering, independent validation, a full BEIR run, and a size study on December 12, 2026. Keep the published release, paper, original U57 and all historical test records unchanged. Do not publish. Each new artifact needs its own measurements.

## B1 document recovery plan, before accessing any corpus

The WSL archive is unavailable. Use the same 15-task, 26-corpus roster as M20. A new matched run of the locked U57 terms2 and released V1 is descriptive only. Neither the previously seen tasks nor BEIR results may select a model. Do not use previous query or relevance caches. No historical reserved payloads. Keep all labels and queries outside this document worker. Validation-only sources stay outside every training step.

Pin the corpus-only objects at the exact M20 revisions using public metadata. Require hashes, member counts and the original document order. Check corpus counts against the archived fp16 shard lengths. Bind all vector shards to document IDs, formatted texts, teacher weights and code, worker, precision and batch settings. Title and body use the original whitespace handling. Keep both queries on identical vectors. Rebuild missing vectors with the pinned Stella teacher, empty document prefix, mean pooling, 1,024-dimensional projection, 512-token limit, float32 compute and normalized vectors stored in float16. This is a new Mac reconstruction. Never imply bit identity to historical CUDA results. Check for usable local matrices with verifiable alignment before duplicating work.

Use private paths and one low-priority Studio worker. Measure actual rates, first-block agreement, resource use and resume at two sizes before scheduling long jobs. Stop above 40 GiB driver allocations, one-minute load above 26 or free disk below 100 GiB. Require two independent reviews before large execution. Checkpoints must be validated on restart. Allow a bounded, reversible smoke only until review. A partial corpus or incomplete task roster cannot yield a BEIR-15 aggregate.

## S1 lossless storage check

Before trying any smaller vocabulary, account for actual bytes of each frozen array. Compress the original D19 model with a standard lossless compressor. Report the byte count and require SHA-256 equality after decompression. Test a separate reversible representation of the fixed features using the tree split indices. Only omit columns never read by either the trees or the native code. Keep model arrays under ignored work paths. Distinguish transfer bytes, installed bytes and resident memory. Cap five minutes. No evaluation access or new retrieval claim.

## S2 low-memory loader, December 12, 2026

Dylan rejects 215 MB of added RSS for the edge target. Investigate storing the same trusted weights on disk and reading selected rows into bounded per-thread scratch space. Keep the small indexing and scalar arrays mapped. Verify a pinned SHA-256 before use with a streaming read. The immutable exact hash identifies the previously validated package. No arbitrary files. Compare stock V1, mapped V1, D19, and direct row reads on the fixed 512-query D19 panel. Also measure D19 trims at all three budgets with the original loader. Use three separate processes per arm, include peak RSS from process startup, after load, after two panel passes, and after the four-task development stream. Measure total RSS, the change relative to initialized imports and query inputs, and unique memory separately. Compare output hashes to D19 and require bitwise parity for all development queries for the new full-size loader. Test concurrent sharing and a read failure. Include a hash-verified demand-mapped control to diagnose the effect of the eager validation pass. Filesystem cache is outside process RSS for direct reads. Use no flush, memory pressure, or claim on slow storage. Cap 10 minutes. Reuse D19 loopback with identical settings and panel if the implementation works. Keep raw timings. Do not change the frozen package, tree cutoffs, or published adapters.

S2 extension before the breadth and timing checks. Replay D22's deterministic 131,072-query training-text stream in three fresh processes for the direct reader. Require identical panel and vector hashes. Compare its checkpoints with the separate original D22 runs. Test the native read-error return with a zero-length file descriptor. Measure D19 settings with V1, mapped V1, and the direct reader in the original adapter slot. The D19 control loader used a different process baseline from D22. This warm comparison cannot establish a memory ceiling for the system or cold I/O costs.

## S3 inspect cache dependence before deployment

The S2 broad stream reports a larger change in psutil USS than in RSS. Before relying on this counter, repeat the D22 stream in a fresh process. Log absolute psutil RSS and USS alongside the kernel's RUSAGE_INFO_V2 resident size, physical footprint, and disk read counter. Compare V1 and row reads. Probe cache sensitivity separately on the fixed D19 panel. Compare warm row reads to reads from an isolated byte-identical copy written and read with macOS F_NOCACHE. Only redirect the row file descriptor, keep the small metadata mapped and warm. Track actual disk read counters, output hashes, and encoding times. Do not flush shared caches. Treat this as a stress test, not device latency. Limit five minutes. Cross-check library hash and output against the two S2 receipts. No relevance or system-wide RAM claim.

## S4 bounded row cache

D19 outputs must stay bitwise identical. After the S3 no-cache slowdown, test one 4-way set-associative cache, keyed by file offsets, for this single immutable model only. Share the fixed cache between threads. Allow roughly 15 MiB for cached rows. Keep the metadata path, scoring and file format unchanged. Run one fresh process with the S3 private uncached copy and one with normal file caching. Measure process memory, kernel disk reads, and median and tail encoding on first and second panel passes and the subsequent 13,509-query development stream. Verify against D19 and compare a shared four-thread replay. Reuse the D19 loopback under normal file caching if parity passes. Input order affects reuse. A repeated panel cannot establish the cost of new queries. Stop after this one budget or five minutes. No release claims.

## B1 addendum for the compact model, December 12, 2026

Before any BEIR query or judgment access, include the private G18 model in the planned descriptive benchmark. Preserve the original U57 comparison. Use one document reconstruction, the same eligible queries, the same [exact method](BEIR_EXACT.md), and three locked encoders. Require complete coverage for all three. Report each task and the 15-task mean separately for each model. Compare G18 against V1 and U57 directly. Preserve the 12 forum rows within their one task. Do not extrapolate from completed documents or score a partial roster as BEIR-15.

| Encoder | Pinned identity | SHA-256 |
| --- | --- | --- |
| Released V1 | model.safetensors from [U57's V1 manifest](u57.json) | fa798c355d9bc602f8314d7ca411c27467787cee19ad15e25390c2f9aaec37d0 |
| U57 | [D19 conversion and parity receipt](d19.json) | 0bfa4759a3922c210f545c52385e47d74dddca0dcd73f2b8c632fec38ba6dd80 |
| Compact G18 | [Private package manifest](compact_build.json) | e2ee647520810baf9ab34634952233529756cd08ed6a85e6dd30102e1919a1ee |

The document worker remains unchanged. This addendum authorizes no query or judgment access. The paired executor still needs source pins, coverage checks and independent review. BEIR cannot select a variant or confirm generalization. A new confirmation needs a separate registration with fresh tasks. G18 cannot inherit U57's T1 score.
