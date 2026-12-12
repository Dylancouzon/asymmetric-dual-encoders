# M24. Constella Zero v2

**Keep V1 selected.** The [eight additional tests](B3_RESULTS.md#eight-additional-tests) produced five gains and three losses. None reached +0.015. [Disabling extra words](B5.md#results) left gains on only three panels. The legal regressions persisted. No further Studio work is running.

The [frozen candidate](V2.md#december-12-decision) gained +0.01944 across [three external tasks](t1.json), short of +0.020. Govt lost 0.00870. The gain on [development](u57.json) was +0.02079. Both intervals cross the target. The [enterprise test](ENTERPRISE.md) stopped on conflicting IDs. A separate [diagnostic](t2_bounds.json) found +0.01687 to +0.01844.

The [private preview](CODEMAP.md#d25) reproduces U57 on this Mac. [Warm request medians](d19_speed.json) were 0.761 ms versus 0.753 ms with 4× oversampling and native rescoring. Files total 507 MB. We did not release a model or change the paper.

The [low-memory prototype](EDGE.md) added 44 MB of RSS after the development stream. It reproduced the original V2 vectors. Warm median top-10 latency rose 2.8% over V1. Cold reads remain a risk.

[BEIR-15 document recovery is paused](BEIR_RECOVERY.md#studio-released-at-the-owners-request). The Studio is free. We have 19 complete corpora and two verified caches covering 10 of 15 tasks. The second queue stopped at 22,528 HotpotQA rows. Keep the pause marker in place. The [local comparison](B3_RESULTS.md) covers 30,373 queries. Compact V2 improved eight of 10 tasks. Touché regressed and Natural Questions was nearly flat.

Dylan accepts +0.015 for a future model with better generalization. [Disabling dedicated words](GENERALIZATION.md) left +0.00694 on development. Short identifier coverage improved, but longer codes without dedicated rows showed no net gain in literal hits.

The [compact package](ROUND2.md#g18-results) retains all extra words at 302 MB and added 40.83 MB of RSS. It gained +0.02001 on development, 0.00078 below U57. [Three new repeats](B4.md) added 40.58 MB of RSS. Four concurrent long queries raised p95 by 14.8% at 10 hits and 24.1% at 100 hits.

[The second round](ROUND2.md#decision) found no reliable generalization gain. Keep the 32-term limit for now. Complete [release checks](INPUTS.md) before shipping. Require fresh evaluation data. Keep T1, enterprise and full BEIR out of selection.

See [findings](V2.md), [log](LOG.md), [code map](CODEMAP.md), and [instructions](../instructions-m24.md).
