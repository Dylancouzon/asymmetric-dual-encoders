# M24. Constella Zero V2

**Closed December 12, 2026. Keep released Zero V1.** Neither full U57 nor compact G18 earned promotion. The paper, released model, document index, and retrieval pipeline remain unchanged.

The [frozen U57 test](V2.md#december-12-decision) missed its original +0.020 target. Compact V2 improved eight of [10 available BEIR tasks](B3_RESULTS.md). None of the [eight additional comparisons](B3_RESULTS.md#eight-additional-tests) reached +0.015. Five BEIR tasks remain incomplete. These results cannot confirm a new model.

[Compression](B4.md) reduced added RSS below V1. It left a large file, slower startup, and higher tail latency for concurrent long queries. [Removing the extra words](B5.md) left gains on only three additional panels.

**Next milestone.** M27 owns new Zero architectures. M25 and M26 belong to Nano. See the [closeout](HANDOFF.md) and [M27 handoff](../m27/HANDOFF.md). The Studio is released. Leave the [recovery queue](BEIR_RECOVERY.md#studio-released-at-the-owners-request) paused. No outstanding M24 job, release, or test access carries forward.

[Interactive comparison](COMPARISON.html) · [Experiment log](LOG.md) · [Code map](CODEMAP.md) · [Original scope](../instructions-m24.md) · [Release checks](INPUTS.md)
