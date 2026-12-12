# Nano V2 continuation findings

December 12, 2026. Keep released Nano in service. The [original decision](FINDINGS.md) remains the first round. See the [continuation methods](ROUND2.md), [execution log](ROUND2_LOG.md), and [code map](CODEMAP.md). The second round is exploratory. No locked confirmation or release decision uses these scores.

## What the current gap permits

Replacing the query encoder with full Stella gained 0.01308 on the two development tasks. A normalized halfway step gained 0.01006. Neither reference meets the product constraints. The [paired intervals](headroom.json) were [0.00889, 0.01738] and [0.00703, 0.01323]. Only 156 of 1,024 question scores changed under Stella. Those changes included 53 losses. Shopping showed 291 improvements and 169 losses. Matching the average teacher direction does not guarantee better rankings.

## What the student learned

All retrieval numbers below compare directly with Nano. They use 1,024 queries on each task, identical document matrices, exhaustive scoring, and equal task weight. A 95% paired interval measures query uncertainty conditional on these tasks and fits. The seed standard deviation measures the variability of mean changes across separate fits. Intervals do not account for the number of exploratory trials. The full receipts include per-task intervals and failed arms.

| Experiment | Questions | Shopping | Mean | Paired 95% interval | Fits |
|---|---:|---:|---:|---:|---:|
| [Layer six residual](middle.json) | +0.00065 | -0.00014 | +0.00026 | [-0.00061, +0.00116] | 3 |
| [Whole encoder alignment](continued.json) | -0.00012 | -0.00049 | -0.00030 | [-0.00134, +0.00071] | 1 |
| [Character edits](continued3.json) | -0.00266 | -0.00245 | -0.00255 | [-0.00425, -0.00097] | 3 |
| [Teacher softmax](preferences.json) | -0.00049 | +0.00151 | +0.00051 | [-0.00095, +0.00192] | 1 |
| [Intact input penalty](repair_scores.json) | -0.00136 | -0.00147 | -0.00142 | [-0.00270, -0.00020] | 1 |
| [Clean alignment, labels and teacher scores](multiview.json) | +0.00117 | +0.00056 | +0.00086 | [-0.00025, +0.00199] | 1 |

The layer-six and character-edit seed standard deviations were 0.00027 and 0.00042. The clean joint loss cleared neither the 0.002 pilot trigger nor the 0.003 three-fit criterion. Single fits cannot establish repeatability. The proposed target remains +0.010.

## Mechanisms and limits

* The three projection blocks span all 1,024 output dimensions. Removing any block with the others fixed leaves a geometric loss on shopping. [Pooled features](readout.json) and [query-dependent gates](gates.json) sometimes improved teacher cosine without improving similarity to independent query anchors. A reduction needs a new learned map or stronger internal states.
* Direct alignment, centered document scores, scale-free scores, and softmax scores gave different task tradeoffs. The latter three helped shopping and hurt questions. The [training pairs](preferences.json) include genuine teacher disagreements and potentially ambiguous negatives. A larger test must preserve source identity and measure both task directions.
* Character and fragmentation training consistently improved substitution cosine. All nine full refits lost clean retrieval. A [separate retained fit](edits.json) lost 0.00568 on substituted inputs, interval [-0.01187, +0.00049]. It also lost 0.00127 on brief queries and 0.00178 with a polite suffix. The study uses synthetic edits and inherited labels. No traffic frequency follows from it.
* [Small adapters](repair.json) and stability penalties did not establish a clean gain. Adding multiple positive views and document contrast directly also fell short. The clean combination gained 0.00086 while the same loss with edits lost 0.00223. A useful denoising method must improve retrieval on messy text while preserving clean results.

## Evidence boundaries

The student remains private. SQuAD and ESCI are development proxies with prior exposure. The approved training sources and attribution remain in the [input record](../m24/INPUTS.md). Repeated experiments can overfit these two tasks. Prior transfer, known BEIR and protected evaluations contributed no selection scores. No current result establishes broad generalization. The historical BEIR roster and deployment baseline remain in the [first decision](FINDINGS.md).

The normalization-only path needed a gradient fix. The [CPU replay](gradcheck.json) shows why a forward test alone was insufficient. The original spelling-fit replay missed its exact weight hash. A separate seed 28 retained its checkpoint before export. Its [new graph](export.json) passed mixed-batch and truncation checks. It remains an engineering diagnostic. No intact seed 25 spelling artifact is claimed.
