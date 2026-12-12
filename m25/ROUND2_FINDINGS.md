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

## Serving on the M5 Pro

We compared [42 randomized trials](round2_timing.json) in three blocks. The same stock Qdrant 1.19.1 collection held 57,638 FiQA points. Each request used HNSW ef 256, binary quantization, fourfold oversampling and rescoring. The panel had 128 queries with a median of nine tokens and a maximum of 28. [Idle samples](timing_idle.json) stopped two attempts. The third started at 88.9% idle. We measured short requests on a plugged-in Mac. We did not measure energy use or sustained low-power behavior.

All times below are milliseconds. The table gives medians of run statistics. The last column measures K2 throughput at four clients. The [K2 summaries](K2_cost_summary.json) include tokenization, encoding, batch size 16, throughput, cold starts, memory, page faults and paired ratios. The [C4 summaries](C4_cost_summary.json) cover the independent spelling checkpoint.

| FastEmbed and requested provider | Nano one client p50 / p95 | K2 one client p50 / p95 | Nano four clients p50 / p95 | K2 four clients p50 / p95 | K2 queries/s |
|---|---:|---:|---:|---:|---:|
| 0.9.1 CPU | 2.43 / 2.99 | 2.36 / 2.80 | 4.13 / 5.49 | 4.02 / 5.33 | 938 |
| 0.9.1 Core ML | 14.84 / 17.03 | 14.44 / 16.47 | 23.41 / 26.95 | 23.19 / 25.62 | 172 |
| Main CPU | 2.38 / 2.80 | 2.37 / 2.78 | 4.49 / 5.86 | 4.59 / 6.02 | 843 |
| Main Core ML | 2.40 / 2.81 | 2.46 / 3.04 | 4.52 / 5.84 | 5.25 / 5.97 | 752 |

On main CPU, K2 encoding took 1.80 ms at p50 against 1.79 for Nano and 1.83 for BGE-small. Tokenization alone took 0.011 ms. The first vector in a new process took 65.79 ms including a 63.40 ms load. The client started at 135.3 MiB RSS. Loading added 208.2 MiB. The measured peak added 235.8 MiB for a total of 371.1 MiB. Server RSS was 604.5 MiB separately. The filesystem and compiled caches persisted. These measurements describe new processes with warm files.

With Core ML requested on main, single requests ran on CPU. Four-client K2 p50 rose 16.2% and throughput fell 11.5% versus Nano. Both missed the proposed limits. The three within-block p50 ratios varied from 1.02 to 1.20. The comparison uses ratios of medians and does not isolate the cause of this variation. K2 batch 16 took 12.03 ms on the accelerated path and 15.96 ms on CPU. The release Core ML batch failure remains a blocker. The observed median top-ten overlap with exact search was 0.9375 for K2 on 16 requests. This is an approximate search check. Only exhaustive retrieval supplies the quality results.

## What the training frequencies contributed

[Source controls](sources.json) tested which frequencies work. Requiring both training domains to agree on common tokens gave -0.00038. A single table over all 131,072 training queries gave +0.00270. Assigning each boundary token the mean content weight gave +0.00246. Letting the rarest subword set its word's weight gave +0.00262. Counting documents in place of queries gave +0.00070. Neither more training coverage nor a different treatment of split words cleared the repeat criterion.

The remaining model combines a clean ranking update with the original query frequency table. The update fits the encoder to the teacher vector, document score distribution, and positive versus negative ranking. Every query uses the same fitted network and table. The [three-fit test](m6.json) compared this combination directly against Nano. The [component comparisons](m6_decision.json) use the same queries and matched training samples.

| Comparison | Questions | Shopping | Equal-task mean | Paired 95% interval |
|---|---:|---:|---:|---:|
| Combined model M6 vs Nano | +0.00487 | +0.00204 | +0.00346 | [+0.00110, +0.00588] |
| M6 vs frequency weights alone | +0.00099 | +0.00084 | +0.00091 | [+0.00006, +0.00181] |
| M6 vs ranking update alone | +0.00367 | +0.00164 | +0.00265 | [+0.00042, +0.00492] |

The three means were +0.00316, +0.00340, and +0.00382. The seed standard deviation was 0.00033. The small marginal effect of the ranking update remains uncertain after many trials. We froze the first fit for a development repeat. Its [private ONNX export](m6_export.json) matched all 2,048 ordered top tens. The package has the same six assets, byte count and parameter count as K2. Maximum coordinate error was below 0.00000009 in the independent weighted mean checks.

## Does M6 tolerate messy queries better?

On the [fixed edited inputs](m6_edits.json), M6 beat Nano by +0.00607 after a letter substitution, +0.00693 after shortening, and +0.00735 after appending a polite request. The original strings on that panel gave +0.00654. Each panel used 256 rows per task. Only 44 shopping queries changed under the shortening rule.

[Paired changes from the original strings](sensitivity.json) show why the overall gain needs care. Substitution cost Nano 0.07384 and M6 0.07432. The difference was -0.00047 with a 95% interval of [-0.00633, +0.00534]. On shopping alone, M6 lost 0.09952. The differential changes for shorter and longer requests were +0.00039 and +0.00081. Both intervals included zero. The tests provide no clear evidence of increased tolerance to edits. The edits can also change the intended answer. We retained the original labels for this diagnostic.
