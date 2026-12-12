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
