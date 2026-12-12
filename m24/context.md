# Context-dependent token weights

The best arm raised macro nDCG@10 from 0.420470 to 0.421326 across four known-test sets. The paired 95% interval for the gain was −0.000342 to +0.002023. ArguAna accounted for most of the gain, at +0.003855. Each other set moved by at most 0.00042 in absolute terms.

| Arm | Held-out Stella cosine | Macro nDCG@10 | Delta vs. v1 and paired 95% interval |
| --- | ---: | ---: | ---: |
| Released int8 v1 | 0.825536 | 0.420470 | — |
| Unigram | 0.866572 | 0.417882 | −0.002588 [−0.006113, +0.000769] |
| Unigram + previous token | 0.867467 | 0.418219 | −0.002251 [−0.005747, +0.001038] |
| Unigram + query context | 0.867456 | 0.417692 | −0.002778 [−0.006332, +0.000623] |
| v1 + centered previous token | 0.827002 | 0.420853 | +0.000383 [−0.000493, +0.001346] |
| v1 + centered query context | 0.827381 | 0.421326 | +0.000856 [−0.000342, +0.002023] |

The fit used 47,952 sampled M15.1 stand-in queries and their cached Stella vectors. A separate 2,048 rows from the same sample measured teacher cosine. Each gate uses the gradient of cosine with respect to the token's scalar weight, with diagonal curvature to set the update size. The two context keys use the previous token ID, or a combination of query length, the token's position, and the previous token's class.

The first three fit arms use a regularized unigram fit. Their cosine gains did not translate to higher mean retrieval scores. The follow-up fit starts from released weights and removes the token-wide gradient contribution before regularizing each contextual update. Both follow-up arms were tested after the first known-test run, and their paired intervals span zero.

At query time, the encoder gathers the released int8 rows and adds a scalar lookup for each token occurrence. It retains square-root count saturation and L2 normalization. The document vectors and exact search procedure stay fixed. A packed table of 32-bit keys and 16-bit weights would take 139,986 bytes for previous-token keys or 77,598 bytes for query-context keys, plus token classes for query context. The test used a Python dictionary and did not measure serving latency.

The final run took 15.45 seconds on the Mac and used 1.54 GB peak RSS. Run from the repository root with `.venv/bin/python m24/context.py`. The script writes `m24/context.json` and requires a fresh output path.

Inputs were the verified release snapshot, `work/m15_1/fit_texts.json`, the corresponding `work/enc/trainq-349777-fp16-3f56966d805c` training cache, and `results/m15_1_released_zero.json`. Evaluation read the local SciFact, NFCorpus, SCIDOCS, and ArguAna public datasets and their verified Stella caches listed in `context.json`. The implementation also read the release encoder, shared and project guidance, and the prior local `weight_probe.py` script. No reserved or confirmation inputs were accessed.
