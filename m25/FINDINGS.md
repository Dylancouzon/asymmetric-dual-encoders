# M25 findings

## Decision on December 12, 2026

**Keep the current Nano.** No variant earned a disjoint repeat. The best observed change fell below one twentieth of the proposed +0.010 target. No new model reached confirmation. This decision covers six bounded approaches. It leaves the broader question of improving Nano open.

The [baseline](baseline.json) uses the public [Qdrant revision](https://huggingface.co/Qdrant/constella-nano/tree/ef9f8585f665b5a2eff02f2db773f1a233d98348). All six runtime files matched the historical preview bytes. The native PyPI path uses raw text, right truncation at 512, masked mean pooling, L2 normalization, and float32 output. The 1,024 values take 4,096 bytes. The deployed graph contains 34,392,832 initializer values. The published model count includes 147,840 more parameters, consistent with a 384-by-384 pooler plus bias. We used the higher 34,540,672 count for all budgets.

## Exploratory exact retrieval

The same Stella matrices served both systems. Nano scored 0.852671 on 1,024 SQuAD questions against 2,067 paragraphs. It scored 0.766515 on 1,024 US shopping queries against 19,166 product titles. Exact products alone counted as relevant. ESCI included 113 duplicate titles under distinct IDs. We kept them and broke score ties by ascending document ID. Source rows, labels, exhaustive rankings, and nDCG agreed with independent checks.

The table gives absolute changes from Nano. The intervals resample the same paragraph groups or shopping queries for both models. They condition on the fitted artifacts and tasks. Seed SD measures differences among three fitted means. The samples can overlap across fits. All intervals are descriptive, with no correction for comparing multiple variants. The [first](screen.json) and [second](extra.json) receipts include task intervals, paired-array digests, and individual fits.

| Change | SQuAD | ESCI | Mean | Paired 95% interval | Seed SD |
|---|---:|---:|---:|---:|---:|
| power0.85 | -0.000932 | -0.000657 | -0.000795 | [-0.001868, +0.000201] | fixed |
| power1.15 | -0.001892 | -0.000856 | -0.001374 | [-0.002725, -0.000080] | fixed |
| ends0 | +0.001576 | -0.000649 | +0.000463 | [-0.001250, +0.002156] | fixed |
| ends2 | -0.000968 | -0.003940 | -0.002454 | [-0.004159, -0.000823] | fixed |
| center0.5 | -0.000890 | +0.000004 | -0.000443 | [-0.002726, +0.001903] | 0.000131 |
| center1.0 | -0.005233 | -0.001421 | -0.003327 | [-0.006699, +0.000045] | 0.000186 |
| bias | -0.000250 | +0.000009 | -0.000120 | [-0.000523, +0.000200] | 0.000034 |
| ridge5 | -0.000217 | -0.000113 | -0.000165 | [-0.001106, +0.000773] | 0.000620 |
| ridge50 | +0.000106 | +0.000022 | +0.000064 | [-0.000603, +0.000751] | 0.000132 |
| margin0.5 | -0.000113 | +0.000004 | -0.000054 | [-0.000261, +0.000120] | 0.000040 |
| margin1.5 | -0.000070 | -0.000051 | -0.000060 | [-0.000318, +0.000173] | 0.000081 |
| margin_shared0.5 | -0.000035 | -0.000112 | -0.000074 | [-0.000214, +0.000041] | 0.000092 |
| margin_shared1.5 | -0.000079 | -0.000141 | -0.000110 | [-0.000333, +0.000073] | 0.000042 |
| layer12 | -0.001836 | -0.001949 | -0.001892 | [-0.003678, -0.000083] | fixed |
| layer8 | -0.003234 | -0.001745 | -0.002490 | [-0.004450, -0.000618] | fixed |
| layer4 | -0.001443 | +0.000795 | -0.000324 | [-0.001554, +0.000835] | fixed |

Dropping CLS and SEP from pooling (ends0) helped paragraph retrieval and hurt product retrieval. It also needs a fallback when a query contains only special tokens. The full-rank ridge diagnostics exceed the cap as separate deployed components. The rank-192 margin updates fit within 34,933,888 parameters. Neither supervised variant consistently helped. The layer changes scale one existing projection block by 1.2. They add no assets.

## Messy queries

We fixed the layer-four diagnostic before the [stress test](stress.json). Neither model changed afterward. We kept the original labels on 256 queries per task. The variants share their source questions. A typo swaps two internal letters in the longest eligible alphabetic word. This can damage an important name or change intent. It measures sensitivity to that edit and does not estimate real traffic.

| Edit | Nano change from clean | Layer four change from clean | Layer four minus Nano on edited input |
|---|---:|---:|---:|
| Letter transposition | -0.10828 | -0.10389 | +0.00457 |
| Missing space | -0.02424 | -0.02217 | +0.00225 |
| Punctuation and spaces | -0.01536 | -0.01302 | +0.00252 |
| Conversational wrapper | -0.03266 | -0.03219 | +0.00064 |

The typo cost Nano 0.06480 on paragraphs and 0.15176 on products. Its equal-task interval was [-0.12941, -0.08791]. The direct layer-four gain on typo inputs had a paired interval of [+0.00123, +0.00827]. The [Studio replay](recheck.json) independently reproduced the paired arithmetic from the same scores. Both models still lost about a tenth of a point. The generalization question remains open. All seven unusual input fixtures returned finite unit vectors.

## Historical BEIR-15 context

The [completed M20 aggregate](../results/m20_beir15_run.json) gives 0.508115 for the incumbent. Twelve CQADupStack forums count as one task. No new model reached the frozen comparison. These historical scores had no role in selection.

| Dataset | Current Nano nDCG@10 |
|---|---:|
| scifact | 0.721097 |
| nfcorpus | 0.363080 |
| scidocs | 0.217710 |
| trec-covid | 0.787116 |
| fiqa | 0.477765 |
| arguana | 0.623296 |
| fever | 0.623098 |
| dbpedia-entity | 0.418977 |
| cqadupstack | 0.385869 |
| msmarco | 0.406316 |
| nq | 0.583800 |
| hotpotqa | 0.610239 |
| webis-touche2020 | 0.275547 |
| quora | 0.880502 |
| climate-fever | 0.247313 |

## FastEmbed on the M5 Pro

We used PyPI 0.9.1 and [FastEmbed main at 0873d9c](https://github.com/qdrant/fastembed/commit/0873d9c029ba57d761dd18eaa768d20151a2260e) with ONNX Runtime 1.32.0. Both used the native Nano registration. A private file path substituted the diagnostic graph. There is no new model registration.

The [execution profiles](profiles.json) separate requested providers from executed kernels. CPU parity passed for both graphs on both versions at batch sizes one, nine, and 16. The nine-row batch included raw lengths 511, 512, 513, and 600.

* Release Core ML supported 347 of 625 graph nodes across 99 partitions. Single-query execution used 99 Core ML kernels and 278 CPU kernels. The 16-row prediction failed for both graphs on this setup.
* Main specialized the graph for 16 rows and 64 tokens. Core ML supported 433 of 434 nodes in two partitions. The single query ran on CPU after one Core ML warmup. With 16 inputs, the profiled session ran twice including warmup. Each run used two Core ML kernels and one CPU kernel. Maximum absolute error for either 16-row result was below 0.00000016. These profiles show the execution provider. They do not identify the physical device used inside Core ML.

The serving test uses the same unchanged binary-quantized Qdrant collection for both graphs. It checks the FiQA corpus text and ID order, matrix digest, six stored vectors, and collection configuration. It sends unrelated development queries solely to measure cost and approximate neighbor overlap. Each request uses cosine distance, top ten, HNSW ef 256, [4x oversampling and native rescoring](https://qdrant.tech/documentation/manage-data/quantization/). BGE-small uses 384 dimensions and serves only as an encoding cost comparison.

### Matched serving measurements

The [timing receipt](timing.json) contains all 30 fresh processes. Each of three rounds randomized model, provider, and FastEmbed version. The 128 queries had a median of nine tokens, a 95th percentile of 18.65, and a maximum of 28. Four ORT CPU threads served each model. The table shows medians of the three run percentiles in milliseconds. Each pair gives p50 and p95. Throughput counts completed searches per second.

| FastEmbed and query encoder | Encoding, one client | Top ten, one client | Queries/s | Top ten, four clients | Queries/s | Batch of 16, encoding only |
|---|---:|---:|---:|---:|---:|---:|
| 0.9.1 CPU, Nano | 2.42 / 3.00 | 3.29 / 4.06 | 297 | 6.07 / 6.97 | 653 | 22.92 / 31.13 |
| 0.9.1 CPU, layer four | 2.46 / 2.97 | 3.31 / 3.88 | 297 | 5.73 / 6.86 | 688 | 23.01 / 29.11 |
| 0.9.1 Core ML requested, Nano | 20.83 / 24.96 | 21.97 / 26.06 | 46 | 40.29 / 51.44 | 98 | Failed |
| 0.9.1 Core ML requested, layer four | 20.21 / 23.24 | 21.36 / 24.49 | 46 | 31.57 / 35.67 | 125 | Failed |
| Main CPU, Nano | 2.46 / 3.02 | 3.31 / 4.01 | 296 | 6.26 / 7.12 | 638 | 22.97 / 31.27 |
| Main CPU, layer four | 2.47 / 2.95 | 3.32 / 3.86 | 299 | 6.36 / 7.13 | 620 | 23.43 / 31.55 |
| Main Core ML requested, Nano | 2.54 / 3.09 | 3.41 / 4.15 | 283 | 6.28 / 7.27 | 623 | 13.56 / 15.45 |
| Main Core ML requested, layer four | 2.55 / 3.07 | 3.42 / 4.08 | 289 | 6.44 / 7.47 | 615 | 14.45 / 15.38 |

The largest macOS benefit came from routing. Main ran single requests on CPU. It reduced median batch time by 41% relative to main CPU for 16 short inputs. The [unprofiled reproduction](export_check.json) confirmed the release error on the same fixed batch. The private export also matched a separate calculation from the original three hidden layers within 1.02e-7.

On main, standalone Nano tokenization took 0.0155 / 0.0278 ms. The encoding figures include tokenization. BGE-small's quantized CPU path took 2.54 / 3.76 ms on main and 2.29 / 3.39 ms on 0.9.1. Nano can reuse the existing Stella graph while staying near that encoding cost. Search used Qdrant 1.19.1. Mean top-ten overlap with exhaustive unquantized search was 95.63% for Nano and 94.38% for layer four on 16 queries per trial. This is approximate neighbor fidelity only.

### Resources and limits

Both Nano packages contain 138,747,311 bytes. BGE-small uses 67,179,163. The main 64-token Core ML cache occupied about 265 MiB per model. The table gives milliseconds for load and first vector from process initialization after imports. RSS figures use MiB. Added RSS measures the constructor. Peak increase subtracts the pre-load baseline from the process high-water mark.

| Main path | Load | First vector including load | Baseline | Added | Final | Peak | Peak increase |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nano CPU | 91.69 | 95.05 | 135.2 | 208.0 | 370.8 | 371.0 | 235.7 |
| Layer four CPU | 90.41 | 93.63 | 135.1 | 207.9 | 370.8 | 371.0 | 235.8 |
| Nano Core ML | 317.42 | 320.78 | 135.2 | 478.8 | 630.4 | 659.2 | 524.0 |
| Layer four Core ML | 317.80 | 320.99 | 135.6 | 478.8 | 632.2 | 659.0 | 523.8 |
| BGE-small CPU | 48.21 | 51.71 | 135.2 | 135.2 | 289.9 | 289.9 | 154.8 |

The server separately used about 604 to 610 MiB. Each process started fresh with OS and compiler caches retained. Input block counts were zero. Major fault counts varied from zero to 8,797. The first main Core ML warmup took about 3.1 seconds before these trials. The timings exclude downloads and first compilation. The Mac ran on battery with powermode 1. This supports local feasibility on this Mac. Energy consumption, smaller devices, long workloads, and fully cold disk access remain unmeasured.

## Release blockers

No tested change met even the repeat threshold. SQuAD and ESCI resemble training sources. Original Nano and teacher exposure cannot be fully reconstructed. The [access log](LOG.md) records source, review, and runtime limitations. Keep fresh external tasks sealed until a new candidate justifies a separate registered confirmation. Any future artifact also needs its own export, licensing, serving, and release checks.
