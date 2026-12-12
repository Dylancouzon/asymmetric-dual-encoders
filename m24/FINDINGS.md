# M24 archive. Collection-specific experiments

These historical experiments fall outside the [release goal](../instructions-m24.md). All scores here are exploratory.

# Zero can use the collection's vocabulary without a second search

The strongest result came from the documents already in the index. We can use their text and vectors once to adapt Zero's token rows. Applications keep the same document vectors, index, and query code. This is useful when a service controls its collection and can refresh a small table as the collection changes.

## What changed

For each WordPiece, gather the existing Stella vectors of documents that contain it. Subtract the collection mean from each vector. Weight each contribution using the term-frequency and length factors from BM25, with k1 of 1.2 and b of 0.75. Normalize the sum, then scale it by inverse document frequency. An absent term contributes zero. For example, the direction for "port" in networking manuals should differ from its direction in shipping records.

Add this vector to the released Zero row offline, then quantize the combined row to int8. We fixed the mixing weight at 0.25 after the four-set pilot. We converted it to one coefficient per collection using 4,096 unlabeled calibration queries from the M15.1 training list. The coefficient is 0.25 times the median ratio of the two pooled vector norms, omitting zero corrections. This approximates the two separately normalized sums. We used no benchmark judgments or benchmark query vectors to build these tables.

The query path keeps square-root term counts, special tokens, normalization, and one dense search. The method uses existing vectors, so it needs no document inference. It approximates a lexical signal in the existing vector space. It cannot guarantee exact term matches.

## Exact search

These are exploratory measurements on known benchmarks. Each row uses matched document vectors and exact cosine search. The first four datasets informed the design. We kept the same settings for the final three. IDF reweights normalized v1 rows with the same calibration procedure.

| Dataset | Queries | Zero v1 | IDF control | Adapted int8 | Change |
|---|---:|---:|---:|---:|---:|
| SciFact | 300 | 0.6097 | 0.6219 | 0.6813 | +0.0716 |
| NFCorpus | 323 | 0.3126 | 0.3165 | 0.3534 | +0.0407 |
| SCIDOCS | 1,000 | 0.1678 | 0.1715 | 0.1876 | +0.0198 |
| ArguAna | 1,406 | 0.5918 | 0.5937 | 0.5997 | +0.0079 |
| FiQA | 648 | 0.3728 | 0.3826 | 0.4057 | +0.0330 |
| TREC-COVID | 50 | 0.5490 | 0.5544 | 0.6317 | +0.0827 |
| **Six-set mean** | **3,727** | **0.4339** | **0.4401** | **0.4766** | **+0.0426** |
| Natural Questions | 3,452 | 0.5173 | 0.5212 | 0.5317 | +0.0144 |

[Six-set results](fold.json) give a paired 95% interval of +0.0351 to +0.0503 for the equal-weight mean gain. The interval against the IDF control is +0.0292 to +0.0439. Randomly reassigning term directions reduced the mean to 0.4026. Keeping two separately normalized tables gave 0.4796. The single float table scored 0.4769 before quantization.

[Natural Questions](nq.json) gave +0.0098 to +0.0190. Its gain was smaller. The run aggregated 180.8 million postings over 2,681,468 documents in 130.5 seconds on the M5 Pro, including tokenization. This excludes reading and verifying the initial vector files, final calibration, and search. The peak process RSS was 6.96 GB including evaluation. One of 3,452 v1 scores differed from the historical run. The mean difference was 0.000020. Both arms used the same local vectors.

Intervals resample queries 5,000 times within each dataset. They condition on these collections, tables, and design choices. TREC-COVID has only 50 queries and gets the same weight as each other dataset. The study cannot establish performance on a new domain. Stella disclosed exposure to ArguAna and FiQA. The first four use M15.1 fp16 caches. FiQA, TREC-COVID, and NQ use earlier caches. Treat matched deltas as the comparison.

## What happens as documents change

We built two tables per collection on complementary random halves and searched every document with each. On queries with one judged relevant document, we can isolate cases where that document contributed nothing to the table.

| Subset | Queries | v1 | Relevant document excluded from build | Included |
|---|---:|---:|---:|---:|
| SciFact | 277 | 0.6107 | 0.6554 | 0.6954 |
| FiQA | 220 | 0.3788 | 0.4058 | 0.4193 |

The [random split](coverage.json) shows a gain even without that document. The result also gives a reason to refresh tables. Real additions, deletions, and topic drift need a time-based test. Treat each table as derived collection data. A rare term can reflect one document. Keep it inside the same access boundary. A shared table across tenants could expose information through its rows.

## FastEmbed and the full request

[FastEmbed #832](https://github.com/qdrant/fastembed/pull/832) moved Zero to NumPy. The local FastEmbed checkout predated this work. We tested isolated sources from [v0.9.1](https://github.com/qdrant/fastembed/releases/tag/v0.9.1) and [main at 523b86d](https://github.com/qdrant/fastembed/tree/523b86d6532c02ef60631d4936533ba02c455d6f). The latter still declares version 0.9.1. Pin the source revision.

Warm query encoding on an Apple M5 Pro used all 648 FiQA queries, seven passes, one string per call. We measured the public query_embed call through the first returned vector. We interleaved main variants in blocks. The released version ran separately with one ONNX CPU thread.

| FastEmbed path | Median µs | p95 µs |
|---|---:|---:|
| [v0.9.1](fastembed_stable.json), v1 ONNX | 43.08 | 58.51 |
| [main](fastembed_main.json), v1 static | 36.21 | 46.72 |
| main, adapted static | 36.29 | 46.88 |
| main, adapted with [local single-query prototype](fast_path.py) | 31.79 | 44.88 |
| main, v1 with local prototype | 31.67 | 44.88 |

The prototype uses the single-string tokenizer and skips counting when all token IDs differ. Repeated IDs keep square-root weighting. The largest coordinate error against the matching reference was 4.48e-8 or less across 4,110 inputs, including truncation, Unicode, and repeats. This is a local experiment. The standard NumPy path already loads the adapted table.

We also used unmodified FastEmbed main with a temporary copy of the existing FiQA binary HNSW graph. All 57,638 points were indexed. Search used hnsw_ef 64, rescoring, and oversampling 2. We interleaved three warm passes over 648 queries. Timings include encoding, local gRPC, search, and result ID processing.

| [FiQA graph check](check_graph.json) | nDCG@10 | Median ms | p95 ms |
|---|---:|---:|---:|
| v1 | 0.3580 | 0.567 | 0.641 |
| Adapted | 0.3993 | 0.565 | 0.637 |

The paired relevance gain was +0.0413 [0.0286, 0.0535]. Timing differences this small do not establish a speedup. This is one graph and one search setting. The historical Zero plus BM25 route remains a useful comparison when a second index is affordable.

[Core ML support](https://github.com/qdrant/fastembed/pull/916) applies to compatible ONNX models. [The router](https://github.com/qdrant/fastembed/blob/523b86d6532c02ef60631d4936533ba02c455d6f/fastembed/common/coreml.py) sends batches under four to CPU. [Nano](nano_check.json) took 14.26 ms on CPU and 13.23 ms with Core ML enabled for batches of 16 short queries. This used a single 64-token compilation size. At batch one both routes used CPU. Zero stayed on NumPy.

## What the earlier experiments missed

M17 supplied judged positives as candidates, but the [loss](../m17src/train.py) never explicitly told Zero to prefer them. That differs from the [v1 finishing stage](../m7/RECIPE.md). Matching Stella's score distribution improved the two corresponding development comparisons by 0.0129 and 0.0128. Adding vocabulary changed them by 0.00035 and 0.00021. Every trained arm still lost to v1. Forgetting prior ranking behavior is plausible. The comparisons do not isolate a cause.

M8 tried replacing teacher targets with centroids of labeled positives. Here we retain v1 and use term statistics over the collection at indexing time. We never train on benchmark documents. M15.1 centering alone lowered released Zero from 0.4205 to 0.4175. [Conditional weights](context.md) and [class pairs](pairs.md) did little outside ArguAna.

For a universal table, I would keep direct relevance supervision on approved labeled data. Use teacher rankings on unlabeled examples and compare against the same training budget with labels alone. Measure early retrieval checkpoints and test on fresh domains. The [November revision of Dubovikov et al.](https://arxiv.org/abs/2607.11465) motivates this separation. [Jang et al.](https://arxiv.org/abs/2604.04734) motivate sampling across the teacher score range. Neither tests Zero's exact architecture.

[pyNIFE](https://github.com/stephantul/pynife) already supports static queries over an existing teacher index. [LightRetriever](https://arxiv.org/abs/2505.12260) trains the document side too. [Bielik-SPLADE](https://huggingface.co/speakleash/Bielik-SPLADE-static-v1.0) uses static word and phrase lookups against a sparse index. These sources provide context. This search does not establish novelty.
