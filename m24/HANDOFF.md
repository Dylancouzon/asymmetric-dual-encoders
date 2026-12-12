# M24 closeout and handoff to Zero architecture research

**Closed December 12, 2026. V1 stays selected.** The research produced a reproducible private candidate, an effective compression method, and evidence of transfer failures. We made no release, paper change, customer index change, or paid compute purchase. Use branch `m27-zero-architecture` for the successor. M26 already belongs to standalone Nano.

## Read the result in five minutes

Open [the 13-page HTML comparison](COMPARISON.html) locally. Pages 1–9 explain the original model and U57. Pages 10–13 cover compact G18. The last page switches between six input conditions. The HTML is self-contained. The older local PDF predates the compact results.

| Question | Measured result | Evidence |
|---|---|---|
| What is the release comparator? | Qdrant/constella-zero, revision `d06c1cc2b0cbf77be922459bfffe063873e69a3b`. V1 uses 32.00 MB on disk. | [File hashes](constella.json) |
| What did we build? | U57 adds 514,460 words and generated forms. Offline Stella targets and shallow trees change how much each term contributes. Above 32 distinct terms the context adjustment stops. | [Architecture and experiments](V2.md), [training inputs](INPUTS.md), [rebuild](d26.json) |
| Did full V2 transfer? | On four development tasks it gained +0.02079. On locked T1 it gained +0.01944 with a 95% interval of +0.01072 to +0.02826. IBM Govt lost 0.00870. The original +0.020 decision stands. | [Development](u57.json), [T1 protocol](TRANSFER.md), [T1 receipt](t1.json) |
| Did the enterprise test confirm it? | No. Four IDs referred to conflicting documents. T2 stopped. A separate sensitivity analysis found +0.01687 to +0.01844. | [Failure](ENTERPRISE.md), [bounds](BOUNDS.md), [receipt](t2_bounds.json) |
| What survived compression? | G18 retains all extra entries. It shrank U57 from 506.60 to 302.33 MB. Development gained +0.02001 against V1. G18 never ran on T1. | [Build](compact_build.json), [paired result](shared_row.json), [checks](compact_check.json) |
| What did broader testing show? | B3 covered 30,373 judged queries across 21 complete corpora. Eight of 10 BEIR tasks improved. Touché lost 0.01449. Natural Questions was nearly flat. No partial BEIR mean. | [Protocol and amendments](B3.md), [tables](B3_RESULTS.md), [receipt](b3_known_scores.json) |
| How well did it generalize? | Five of eight additional panels improved. None reached +0.015. Both AILA tasks lost on the same 50 questions. NevIR full-pool ranking improved while strict pair accuracy fell from 14.68% to 13.30%. | [Panel results](b3_panels.json), [sensitivity](b3_sensitivity.json) |
| How much depends on vocabulary? | Disabling extra matches in U57 left +0.00694 on development. Only three of eight additional panels retained gains. Removing a space on WANDS put G18 0.01102 below V1. | [G1–G6](GENERALIZATION.md), [B5](B5.md), [40 edit comparisons](b5_stress.json) |
| What is the deployment cost? | G18 added 40.58 MB of RSS against 47.58 MB for V1. Total Python RSS was 204.57 MB. First vector took 113.56 vs 15.69 ms. | [B4 startup](b4_start.json), [repeat report](B4.md) |
| Does rescoring absorb the overhead? | Warm one-caller top-10 median rose 3.76%. Four callers with long queries raised p95 by 14.80% at 10 hits and 24.06% at 100. The separate uncached stress measured encoding alone. | [B4 timings](b4_cost.json), [search configuration](compact_speed.json) |

Changes are absolute exact nDCG@10 unless marked otherwise. The +0.015 target applies prospectively to a model with better generalization. Neither the smaller target nor G18 changes the T1 verdict. The eight extra panels share inputs and cannot support an independent eight-task average.

## What to carry forward

* **Keep the controls.** V1 is the release reference. Use U57 and G18 to separate architectural effects from packing. G1 with word matches disabled still inherits information learned from whole words. A truly vocabulary-independent experiment needs a separate fit.
* **Keep the original failure cases at the family level.** [G6](GENERALIZATION.md#g6-results) improved short mixed-code literal hits from 77 to 113 of 359. Longer codes without their own rows stayed at 128 of 305. Test held-out families, abbreviations, and real intent. Never special-case the examples.
* **Do not repeat weak branches by renaming them.** [The first screen](UNIVERSAL.md), [V2 trials](V2.md), and [second round](ROUND2.md) cover phrase and code lookups, ranking losses, row interpolation, automatic spelling repair, wider context, and global projection. Synthetic wins reversed on authored text. Lower teacher error often failed to improve retrieval. Reopen a branch only with a different mechanism and a test that distinguishes it from its predecessor.
* **Retain the negative evidence.** [Collection-specific work](FINDINGS.md) is outside the product scope. [Trimming](TRIM_RC.md), [demand loading](EDGE.md), and [MLX speed tests](BEIR_RECOVERY.md) answer separate deployment questions. MLX pilot outputs never entered the original teacher index.
* **Keep release blockers explicit.** The adapter is private and Mac-specific. Stock FastEmbed needs a supported implementation, cross-platform parity, and low-memory hardware checks. Complete [licensing, attribution and provenance review](INPUTS.md#outstanding-decisions) before distribution.

## Final state and access boundaries

The [experiment log](LOG.md) preserves the chronological method and failures. [CODEMAP](CODEMAP.md) records the commands and dependencies. The last result commit was `1c9e9ea`. M24 measurements retain their actual FastEmbed revisions. G18 used main at `0873d9c029ba57d761dd18eaa768d20151a2260e`.

The final B3 and B5 receipts passed replay. B3 checked every query score independently and rescanned 261 sampled top tens. B4 replayed 68,736 measured end-to-end requests. Independent review records are in [B3](B3.md), [B4](B4.md), and [B5](B5.md). Keep the private inputs, access logs, individual outcomes, model assets, and unredacted intermediate out of Git.

The Studio worker stopped at 22,528 HotpotQA documents. Leave the pause marker and checkpoints intact. HotpotQA, MS MARCO, Climate-FEVER, FEVER, and DBpedia-entity remain outside B3. The old WSL archive is unavailable. No remote machine, old deadline, login, or open queue is a prerequisite for M27.

Do not reopen T1, T2, the B3 or B5 inputs, or any closed confirmation. Preserve the protected paths in the [project rules](../CLAUDE.md). Physics and Programmers are exposed development forums. Use only their original development loaders. All BEIR tasks remain known tests. Keep RepLIQA reserved for Nano. The [new mandate](../instructions-m27.md) governs the next decision.
