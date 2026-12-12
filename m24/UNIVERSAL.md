# Initial universal screen for Constella Zero

The [independent V2 report](V2.md) covers subsequent tests of the training proposal.

Keep the paper on schedule. The first 20 changes to Constella Zero produced no convincing improvement across domains. They all used one fixed table per variant. No customer would have to fit a model or change a document vector.

## Training proposal before U4 and U5

Teach Zero to improve the rankings where Stella helps, while preserving rankings it already gets right. Use only licensed, screened training pairs. The main comparison needs three runs from the same checkpoint with identical batches and training budgets.

1. Continue v1 with direct supervision from judged positives and negatives.
2. Keep that supervision and add Stella's ranking distribution on every batch.
3. Keep the same supervision and add Stella's ranking distribution only where Stella ranks a judged positive above a judged negative that v1 misorders.

In the third run, apply the extra loss only to those pairs. Compute all teacher and v1 scores offline. Compare against untouched v1 as well. Preserve the tokenizer, square-root pooling, int8 export, and FastEmbed implementation. The experiment changes how Qdrant builds the weights. The deployed query path stays identical.

The [M17 loss](../m17src/train.py#L346) used teacher distributions and vector alignment without an explicit loss on positive labels. The [v1 recipe](../m7/RECIPE.md) finished with supervised training. This difference suggests a test. It does not explain M17's regression by itself.

Use the existing development results to design the trial. Reserve fresh domains for a later registered comparison of one frozen candidate against v1. Check actual training overlap, multiple seeds, uncertainty by domain, regressions, resident memory, and single-query latency before release. The earlier collection-specific experiment changes the weights for each customer and is outside this comparison.

## What the Mac measured

The [published checkpoint](constella.json) matches Qdrant's repository at revision d06c1cc2b0cbf77be922459bfffe063873e69a3b. The old local cache name points to the same artifact. We used [FastEmbed's static implementation](https://github.com/qdrant/fastembed/blob/523b86d6532c02ef60631d4936533ba02c455d6f/fastembed/text/static_embedding.py) for the baseline and every variant. Each produces one 1,024-dimensional vector from text alone. Every column used exact search on identical Stella document vectors within a task.

| Development task | Queries | Documents | Zero v1 | Best mean variant | Full Stella | Queries where Zero beat Stella |
|---|---:|---:|---:|---:|---:|---:|
| SQuAD validation | 10,570 | 2,067 | 0.82937 | 0.82987 | 0.87820 | 785 |
| ESCI US sample | 1,024 | 19,166 | 0.74711 | 0.74714 | 0.77695 | 252 |
| Physics forum | 1,039 | 4,096 | 0.59966 | 0.60383 | 0.70701 | 100 |
| Programming forum | 876 | 4,096 | 0.53274 | 0.53034 | 0.66674 | 75 |

The [20 comparisons](comparison.json) cover eight changes to token weights or directions, six contrastive updates on vocabulary probes, and six changes to word forms. The same variant appears in every row of the table. It moves related word forms 25% toward each other when Stella also treats them as similar. Its equal-weight mean changed from 0.67722 to 0.67780. The descriptive 95% interval on the difference spans −0.00071 to +0.00189. The estimate benefited from selection among 20 alternatives. These intervals do not adjust for that selection.

[Full Stella](teacher_check.json) gains 0.13400 on programming. Its losses on the 75 questions where Zero wins cost 0.02258 when averaged across all 876 questions. A larger teacher can supply useful supervision and still erase good rankings. The question is whether selective supervision transfers to new domains.

SQuAD and ESCI contributed other splits to v1 training. We count the source paragraph for SQuAD and Exact judgments for ESCI. The forum tasks use all positives plus sampled distractors. Their full versions influenced earlier model selection. The [log](LOG.md) specifies all reductions. Intervals use 5,000 paired draws by article for SQuAD and by query elsewhere. They omit variation across training seeds and domains.

## External diagnostic tests

We compared only released Zero and the prompted Stella teacher here. Both sets were evaluation only. No normalized query matched any of the four M24 development tasks after case folding and whitespace normalization. This check cannot establish independence from training data.

| External task | Queries | Documents | Zero v1 | Full Stella | Difference |
|---|---:|---:|---:|---:|---:|
| [MLQuestions dev](https://huggingface.co/datasets/mteb/MLQuestions), complete | 1,500 | 11,000 | 0.51953 | 0.63849 | +0.11895 |
| Same queries, duplicate texts collapsed | 1,500 | 9,211 | 0.57394 | 0.69373 | +0.11979 |
| [TempReasonL1](https://huggingface.co/datasets/mteb/TempReasonL1), complete | 4,000 | 12,504 | 0.00732 | 0.01000 | +0.00268 |

MLQuestions assigns one positive ID per query. For 415 questions, at least one other ID has identical answer text. Collapsing duplicates changes the search space and removes ambiguous matches. The comparison between the encoders barely moves. On date arithmetic, both encoders struggle. Closer imitation of Stella alone offers little measured benefit on this task.

The [primary scores](external.json) use exact float32 dot products. A [second calculation](check_external.json) used the NumPy release encoder, float64 dot products, and direct counting of documents ahead of the positive. Every positive rank through 10 matched, including the duplicate sensitivity check. Both calculations used the same document vectors and labels. These are exploratory measurements under this retrieval setup.
