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

## Which result came closest?

The [larger clean fits](scaled.json) used 32,768 training queries each. The best mean change was +0.00046 with anchors from the other domain. Weighting examples by the incumbent error hurt by 0.00077. The [six stops](scaled_stage.json) hold for these sources, losses and update budget. Adding more examples from the same sources did not establish the required improvement.

The [pooling pilots](pooling.json) gave a stronger lead. Giving each word one vote cost 0.01472. Weighting tokens by their rarity in training helped. This changes the aggregation of the same contextual states without changing the documents. A second rule gave more weight to tokens far from the query's mean representation. The table shows the direct comparison against Nano.

| Change | SQuAD | ESCI | Mean | Paired 95% interval | Seed SD |
|---|---:|---:|---:|---:|---:|
| [Rarity in training queries](idf.json) | +0.00388 | +0.00121 | +0.00254 | [+0.00032, +0.00482] | 0.00027 |
| [Contextual distance](pooling.json) | +0.00226 | +0.00024 | +0.00125 | [+0.00017, +0.00242] | Fixed |
| [Both together](combination.json) | +0.00360 | +0.00160 | +0.00260 | [+0.00017, +0.00510] | 0.00018 |

The combination's [increment over rarity alone](versus.json) was +0.000057, interval [-0.00069, +0.00075]. The extra calculation has no established benefit. Even the best mean fell below 0.003. Its descriptive upper bound fell below 0.010. These estimates follow many comparisons. They cannot establish performance on new collections.

The [comparison inventory](clean.json) covers 38 direct student variants before the final combination. K2 had one pilot and two verification fits. The reviewer regarded the counting operation as deterministic. We counted the 30,522 fitted weights as learned because resampling changes them. The pilot used seed 25 and the learned trigger of 0.002. Applying the stricter fixed threshold would have stopped the arm earlier. Neither interpretation qualifies the model.

## The private K2 export

The [retained K2 diagnostic](idf_export.json) uses seed 25. For each WordPiece, count training queries containing it. Divide the number of training queries plus one by this count plus one. Add one to the natural logarithm of that ratio. Divide by the vocabulary median and take the square root. Set both boundary tokens to one. The 30,522 float32 weights are fixed before deployment. The ONNX graph gathers them using the ordinary input IDs. It multiplies token vectors before the native masked mean and normalization.

This adds 122,259 package bytes. The complete package occupies 138,869,570 bytes. The deployed graph contains 34,423,354 initializer values. The conservative budget is 34,571,194. The six runtime files remain the only serving assets. The export reproduced every ordered top ten on both tasks. Maximum vector error stayed below 0.00000007, including the boundary and mixed-batch cases.

The [known stress diagnostic](idf_edits.json) uses 256 further positions within each original development sample. Each edited query keeps its original labels. The seed 25 change was +0.00394 on the unedited panel, +0.00481 on substitutions, +0.00417 on brief inputs and +0.00540 on polite suffixes. Both tasks moved positively on each edit. The substitution interval ran from -0.00003 to +0.01010. Some edits left inputs unchanged. Only 44 shopping queries changed under the brief rule. No inference about real traffic or unrelated domains follows.

[FastEmbed main](idf_dispatch-main.json) passed the CPU and Core ML checks. One query used CPU while the fixed graph warmed up. Core ML supported 435 of 436 graph nodes in two partitions for the fixed length of 64. The 16-query batch used that graph with a maximum coordinate error below 0.00000015. [Version 0.9.1](idf_dispatch-release.json) supported 349 of 627 nodes over 99 partitions. Its Core ML batch of 16 failed. This is a private local artifact using the stock Nano model entry. FastEmbed has no separate public K2 entry.
