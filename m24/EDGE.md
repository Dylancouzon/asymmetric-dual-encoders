# Zero V2 on memory-constrained machines

December 12, 2026. Keep V1 selected. Keep the complete V2 vocabulary in the next device test. The same vectors can use substantially less process memory by changing row access. Slow storage remains a risk. All results here are exploratory measurements on a Mac with a private FastEmbed adapter.

## File size and vocabulary

[Lossless compression](pack_check.json) reduces 506.6 MB to 459.7 MB for transfer. Packing split decisions preserves 471,409,430 feature comparisons and the exact values of two numeric columns. That layout takes 468.5 MB installed or 429.1 MB compressed with the existing supporting files. It needs a new loader. Neither is a memory result.

[Trimming](trim_rc.json) to 160k, 260k, or 360k extra rows cuts the original package to 237, 313, or 389 MB. Mean development gains over V1 fall to +0.01726, +0.01882, or +0.01977 respectively. The full model gained +0.02079. The 360k trim lost 0.00102 relative to V2, with a pointwise paired interval of −0.00165 to −0.00049. All three miss the [screen](TRIM_RC.md). None qualifies for promotion. No transfer or benchmark judgments informed selection.

## Resident memory

[RSS](row_test.json) measures resident pages in one process. The baseline includes Python, imports, and all input texts. Subtract that baseline from each snapshot. Include file-backed pages mapped into the process. The operating system can also use memory outside that process for its file cache. Decimal MB throughout.

| Loader | After first vector | After 512 queries twice | After 13,509 more | Total process at end |
| --- | ---: | ---: | ---: | ---: |
| V1 default | 46.2 | 46.4 | 46.6 | 209.5 |
| V1 mapped | 15.4 | 30.9 | 44.0 | 206.8 |
| V2 D19 | 173.1 | 214.0 | 329.0 | 491.9 |
| V2 without the eager validation scan | 14.9 | 79.6 | 244.5 | 407.5 |
| V2 direct reads | 14.0 | 25.0 | 28.9 | 191.8 |
| V2 with 14.2 MB row cache | n/a | 38.9 | 43.7 | 206.7 |

The first five rows are medians across three independent processes per loader. D19 originally measured 214.7 MB with a different baseline. The final row uses [one process](row_slots.json) with the same inputs and a separate timing harness. It starts with the first pass instead of one extra query. These are snapshots. They provide no upper limit on future workloads, total machine memory, or the size of a standalone native application.

The direct reader keeps the small index and scalar fields mapped. It reads larger rows with pread into stack buffers. An exact hash identifies the previously validated immutable D19 file. Loading still reads the entire model once. The optional cache uses 14,229,504 bytes of four-way associative storage shared across threads, keyed by offset. It assumes exactly one immutable model per process. Never use this prototype with arbitrary models or mutable paths. Both loaders reproduced D19 output bytes on all development texts and a four-thread replay of the 512-query panel.

[Broader inputs](row_speed.json) produced 17.1 MB added RSS with direct reads and the original D22 baseline after 131,072 queries. The vector digest matched. The same run reported 507.4 MB added USS. [A separate kernel check](row_cache.json) confirmed resident size matched RSS at every checkpoint. The process ended at 272.6 MB resident with a 188.7 MB physical footprint, while psutil reported 693.8 MB unique. Discard that private-memory estimate. Different baseline allocations prevent direct subtraction across studies.

## Retrieval and disk reads

Each warm trial reused D19's randomized order over 24,576 requests. The same local Qdrant collection held 57,638 binary-quantized points with HNSW ef 256, 4× oversampling, and native rescoring. Requests include query encoding and gRPC IDs and scores. There is no external reranker. Each comparison uses its contemporaneous control.

| One lane, 10 hits | V1 median / p95, ms | V2 median / p95, ms |
| --- | ---: | ---: |
| [Direct reads](row_speed.json) | 1.049 / 1.139 | 1.113 / 1.287 |
| [Cached reads](row_slots.json) | 1.043 / 1.210 | 1.073 / 1.216 |

Cached median overhead was 2.8%. At four lanes and 100 hits, p95 rose from 6.089 to 6.702 ms. Repeated warm inputs favor caching. Small timing differences are hardware and load dependent.

The private F_NOCACHE copy bypassed normal caching for large row reads only. The index stayed warm. Uncached direct encoding took 5.083 ms median versus 0.114 ms warm. With the small application cache, first-pass encoding took 1.444 ms, a repeat took 0.105 ms, and the subsequent development stream took 0.556 ms median and 1.801 ms p95. The last stream still read 1,377 MB. Query inputs overlap the panel. These stress measurements exclude Qdrant. Native low-power hardware, genuinely small available RAM, cold startup, sustained tail latency, energy, and new query distributions remain unverified.

## Replay

Use the D19 FastEmbed checkout and environment from [the code map](CODEMAP.md). Run trim_rc.py verify, row_test.py verify, row_speed.py verify, row_cache.py verify and row_slots.py verify with the repository Python from the root, prefixing each script with m24/. To regenerate, use separate scratch copies without the respective receipts. Build D19 first, then run trim_rc.py, pack_check.py, row_test.py, row_speed.py, row_cache.py and row_slots.py in that order. Retain the generated native files between steps. The S3 verifier binds the S2 timing library to the S2 parity library. The cached reader builds a separate library with its own receipt.

## Review and access audit

I checked the reviewers' read lists against their briefs. Each read the shared and project guidance and instructions-m24.md. All paths below are under m24. Neither reviewer opened benchmark payloads, protected paths, or confirmation records.

- Context reviewed S2 and S4 using RELEASE.md, row_io.h, row_io.py, row_test.py and its JSON, row_speed.py and its JSON, row_cache.py, row_slots.py and its header and JSON, d19.json, d19_speed.json, d22.json, term_native.cpp, native_public.cpp, term_native.py, fastzero.py, fastzero_timing.py, native_timing.py, and deployment_limits.py. The S2 receipt comparison confirmed library identity. S3 now enforces this check. The conflicting USS readings led to the kernel check. S4 had no essential blockers for one trusted model per process.
- Directions reviewed S1 and S3 using RELEASE.md, PACK.md, pack_check.py and its JSON, row_io.py, row_io.h, row_test.py and its JSON, row_cache.py and its JSON, row_speed.py and its JSON, term_native.cpp, and deployment_limits.py. No essential findings. The reviewer verified the conflicting USS and resident readings, the stress comparison, and the storage distinction.
- Papers independently checked the trim implementation and packed task flags within the brief covering TRIM_RC.md, trim_rc.py, trim_rc.json, trim_rc.npz, fastzero.py, public_eval.py, term_native.py, native_build.py, term_native.cpp, native_public.cpp, and u57.json. The reviewer confirmed all trims missed the gates. I separately replayed all seven contrasts and verified the packed parent flags.
