# M27. New query architectures for Constella Zero

**Closed on December 12, 2026. Keep Zero V1.** See the [final decision](m27/STATUS.md) and [findings](m27/FINDINGS.md). The original mandate follows for reference. No further work is scheduled.

Dylan authorized this successor on December 12, 2026. M24 closed with V1 retained. M25 and M26 belong to Nano. Read [the handoff](m27/HANDOFF.md), [status](m27/STATUS.md), [code map](m27/CODEMAP.md), and [experiment log](m27/LOG.md). Follow the shared and [project instructions](CLAUDE.md). Work autonomously within this scope.

## Decision

Can one general-purpose, commercially distributable query model improve on released Constella Zero V1 without changing customer collections or retrieval? Use +0.015 absolute equal-task mean exact nDCG@10 on fresh domains as the minimum for a better-generalizing successor. Preserve the original +0.020 verdict for M24. A development win only justifies further testing.

## Go wide, go deep, and prioritize original ideas

Dylan wants a serious search for new mechanisms. Question the need for a lookup table, the training target, the representation of order and meaning, and how compute is distributed between training and inference. The next session owns the investigation. A few quick probes or a literature summary do not complete it.

* **Go wide.** Start multiple independent hypotheses from different failure mechanisms. Use cheap subagents in parallel for primary-source research, contrary evidence, and independent ideas. Search recent papers and adjacent fields. Verify promising claims against original work. Generate ideas from the constraints before reading suggested solutions. Reserve substantial effort for approaches absent from the project and the literature you find. State what you searched. Never claim worldwide novelty on that basis.
* **Go deep.** Build the smallest decisive test for each idea. Move promising results through a second independent fit or reproduction, component removal, unfamiliar authored queries, and real deployment measurements. Follow through to a runnable model if the evidence supports it. Combine independent gains only after measuring the joint build.
* **Move on promptly.** Write the expected effect, time limit, stop rule, and closest prior attempt before scoring. Separate an implementation failure from a failed hypothesis. If the mechanism works but ranking stays flat, archive it and change direction. Reopen a weak branch only with new evidence and a discriminating test. Never promote noise, synthetic-only wins, or a better proxy loss.
* **Know when to stop.** Close a research round when a locked candidate has a defensible decision, or materially different approaches have exhausted their stated tests. Record negative evidence, uncertainties, and what would change the decision. A failed round alone cannot prove an architectural ceiling.

## Product boundary

* Build once at Qdrant. Accept only the query text. Return one normalized 1,024-dimensional vector compatible with the existing frozen Stella document vectors. Preserve one ordinary Qdrant search. Keep all customer vectors, index schema, and pipeline unchanged.
* Use no online neural inference, remote model calls, customer data fitting, collection vocabulary, collection statistics, calibration, routing by dataset, second search, custom server, or required external reranker. Offline neural teachers are allowed. Measure every online CPU operation. The 35M Nano parameter cap does not apply to Zero.
* Native Qdrant features such as oversampling and rescoring are allowed. Keep search settings matched. Separate exact relevance from ANN recall and end-to-end deployment measurements.
* Target FastEmbed **main**, including unreleased improvements. Pin its revision. Verify both the released control and candidate after upgrades. Preserve the ordinary query API. A research adapter is acceptable for exploration. Shipping requires a maintainable implementation and a verified install path.
* Design for low-power, low-memory machines. Use 50 MB added RSS and less than 10% median end-to-end overhead over V1 as working engineering screens. Report file bytes, total and incremental RSS, startup, disk reads, encode time, and p50 and p95 under concurrency. A warm median cannot excuse severe tail or cold-read regressions. Doubling retrieval latency is unacceptable. File growth is acceptable within reason.

## Evidence and access

Use the four exposed M24 development tasks for continuity. Add separate development domains to test transfer. Hold out entire domains from fitting. Keep a distinct untouched confirmation suite. Before selecting any candidate, explain the largest individual losses and dependence on vocabulary matches. Before confirmation, commit the exact model bytes' hashes, comparator, data identities, eligibility, metric, domain-loss rule, uncertainty method, decision rule, and access plan. Test all chosen tasks. Report the paired interval and individual regressions. Distinguish an observed target crossing from confidence that the true gain clears it.

Read the [exposure list](m27/HANDOFF.md#data-boundaries) before dataset discovery. Preserve protected surfaces and all spent decisions. Do not search results/ or work/ recursively. Use allowlisted paths. Never overwrite results/perquery.json. Never reopen historical protected inputs. Evaluate only through reviewed executors where required.

Require commercial rights for every training input and derived artifact, including teacher targets, negatives, and generated examples. Document licensing, provenance, and attribution. Licensed evaluation-only datasets may support benchmarking under their terms. Keep them out of every fitting and example-generation path. Exclude unlicensed material. Check inherited exposure separately.

Run cheap reversible exploration without a review queue. Obtain independent adversarial review of tangible gains or consequential findings. Require two independent reviews of the complete executor before expensive or irreversible execution. Name the goal, essential findings only, exact file allowlist, and all read exclusions in every brief. Audit each access list. Reproduce findings and recheck substantive fixes. Apply the project review limits.

## Operations

Use the local Mac and free resources. No spend budget. The Studio was released. No remote workload or reserved machine carries over. Coordinate only real contention or exclusive timing windows. Keep routine progress in the log. Do not send other sessions status chatter.

Commit and push coherent checked batches often on `m27-zero-architecture`. Preserve failures. Keep raw inputs, credentials, per-query outcomes, and model packages out of Git. Leave the paper, published models, other worktrees, and release decisions unchanged. Do not publish or open a PR. Record the evidence and remaining release blockers for Dylan.
