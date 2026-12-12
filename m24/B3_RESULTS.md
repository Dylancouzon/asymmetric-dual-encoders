# Constella Zero compact V2 on a frozen index

**Keep V1 as the default.** Compact V2 improved eight of the 10 complete BEIR tasks we could run. Six gains exceeded +0.015. Touché regressed. Natural Questions showed little overall change and a loss on queries without extra word matches. These results leave generalization unresolved.

## BEIR coverage

All three encoders searched the same 4,316,260 document vectors across 21 corpora. We scored all 30,373 judged queries. The [plan](B3.md) excludes five incomplete tasks by availability and cost. They are HotpotQA, MS MARCO, FEVER, Climate-FEVER, and DBpedia-entity. This is a descriptive comparison on known tests. We report no BEIR-15 average or confirmation claim.

Each score is exact nDCG@10. The change compares compact G18 with released V1. The last column isolates the cost of compression relative to full U57. The 95% intervals use paired query resampling within each corpus and group identical text. They apply separately to each row. They do not account for multiple comparisons, training variation, or new domains.

| Task | Queries | V1 | Full | Compact | Change | 95% interval | Compact − full |
|---|---:|---:|---:|---:|---:|---:|---:|
| SciFact | 300 | 0.61013 | 0.64804 | 0.64368 | +0.03354 | +0.01178 to +0.05527 | -0.00436 |
| NFCorpus | 323 | 0.31322 | 0.35233 | 0.34919 | +0.03597 | +0.02268 to +0.05048 | -0.00315 |
| SciDocs | 1,000 | 0.16769 | 0.18596 | 0.18527 | +0.01757 | +0.01297 to +0.02260 | -0.00069 |
| TREC-COVID | 50 | 0.54928 | 0.63866 | 0.63580 | +0.08652 | +0.03523 to +0.14206 | -0.00286 |
| FiQA | 648 | 0.37276 | 0.39974 | 0.39945 | +0.02669 | +0.01739 to +0.03659 | -0.00029 |
| ArguAna | 1,406 | 0.59346 | 0.59851 | 0.59851 | +0.00505 | -0.00247 to +0.01288 | +0.00000 |
| Touché-2020 | 49 | 0.23011 | 0.21562 | 0.21562 | -0.01449 | -0.02622 to -0.00304 | +0.00000 |
| Quora | 10,000 | 0.85027 | 0.86440 | 0.86419 | +0.01391 | +0.01164 to +0.01618 | -0.00021 |
| Natural Questions | 3,452 | 0.51743 | 0.51741 | 0.51667 | -0.00076 | -0.00547 to +0.00401 | -0.00074 |
| CQADupStack | 13,145 | 0.34156 | 0.36144 | 0.36066 | +0.01910 | +0.01668 to +0.02155 | -0.00078 |

CQADupStack gives each of its 12 forums equal weight. All 12 improved. Physics and Programmers were development tasks. All 1,915 of their queries match development inputs by token bag.

On NFCorpus, 13 queries matched training questions by token bag. Removing them leaves +0.0327 on the other 310. The check cannot rule out paraphrases or inherited exposure. Stella discloses exposure to FiQA and ArguAna.

On Natural Questions, 996 queries matched at least one dedicated word. Their gain was +0.0309. The other 2,456 lost 0.0136. On Quora, both groups improved by +0.0303 and +0.0064 respectively. Different queries populate each group. The comparison cannot isolate what matching a word caused.

The ArguAna join stopped before scoring because five sole positives were missing. The [amendment](B3.md) counts these queries as zero for every model and keeps them in every denominator. Independent scoring reproduced every query score. A separate full scan reproduced 189 sampled top tens across all three models.

See the [aggregate receipt](b3_known_scores.json) for all paired changes, subsets, identities, and top-ten changes. Keep individual inputs, rankings, and outcomes private.

## CQADupStack forums

| Task | Queries | V1 | Full | Compact | Change | 95% interval | Compact − full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Android | 699 | 0.44307 | 0.45723 | 0.45572 | +0.01265 | +0.00470 to +0.02135 | -0.00151 |
| English | 1,570 | 0.36901 | 0.38667 | 0.38663 | +0.01762 | +0.01124 to +0.02435 | -0.00003 |
| Gaming | 1,595 | 0.49429 | 0.52213 | 0.52130 | +0.02702 | +0.02013 to +0.03406 | -0.00083 |
| GIS | 885 | 0.34090 | 0.35415 | 0.35291 | +0.01201 | +0.00351 to +0.02075 | -0.00124 |
| Mathematica | 804 | 0.23750 | 0.25952 | 0.25831 | +0.02080 | +0.01227 to +0.02909 | -0.00121 |
| Physics | 1,039 | 0.39563 | 0.41634 | 0.41764 | +0.02201 | +0.01405 to +0.03026 | +0.00130 |
| Programmers | 876 | 0.33897 | 0.35876 | 0.35819 | +0.01921 | +0.01093 to +0.02726 | -0.00057 |
| Stats | 652 | 0.31176 | 0.33687 | 0.33471 | +0.02295 | +0.01292 to +0.03280 | -0.00216 |
| TeX | 2,906 | 0.23712 | 0.25663 | 0.25569 | +0.01857 | +0.01370 to +0.02353 | -0.00093 |
| Unix | 1,072 | 0.30581 | 0.32638 | 0.32559 | +0.01978 | +0.01153 to +0.02821 | -0.00079 |
| Webmasters | 506 | 0.33822 | 0.35799 | 0.35634 | +0.01812 | +0.00793 to +0.02868 | -0.00165 |
| WordPress | 541 | 0.28642 | 0.30458 | 0.30489 | +0.01848 | +0.00712 to +0.03034 | +0.00031 |

## Eight additional tests

**None reached +0.015.** Five point estimates favored compact V2 and three favored V1. Finance improved. Both small AILA tests fell on the same questions. Across all eight, the largest absolute difference between full and compact V2 was 0.00083. The larger package would leave the main weaknesses intact.

We evaluated 5,258 query instances on seven document collections containing 137,927 rows. The two revision panels share one matrix. The two legal panels from AILA share 50 questions. We report no pooled score. These are exploratory checks on frozen encoders. Any future model selection needs a separate test.

| Panel | Docs | Queries | V1 | Full | Compact | Change | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| WANDS | 42,994 | 480 | 0.73947 | 0.74220 | 0.74190 | +0.00243 | -0.00420 to +0.00865 |
| FinQA | 380 | 1,138 | 0.49553 | 0.50880 | 0.50809 | +0.01257 | +0.00587 to +0.01945 |
| HumanEval | 158 | 158 | 0.57627 | 0.58154 | 0.58237 | +0.00610 | -0.01540 to +0.02865 |
| NevIR | 2,766 | 2,766 | 0.55497 | 0.56392 | 0.56393 | +0.00896 | Paired queries |
| AILA statutes | 82 | 50 | 0.28383 | 0.23424 | 0.23424 | -0.04959 | -0.08112 to -0.01846 |
| AILA cases | 186 | 50 | 0.24316 | 0.21061 | 0.21061 | -0.03255 | -0.07542 to +0.00558 |
| ReCaRe rationale | 91,361 | 113 | 0.10059 | 0.10320 | 0.10320 | +0.00261 | -0.00743 to +0.01216 |
| ReCaRe revision | 91,361 | 503 | 0.11690 | 0.11354 | 0.11351 | -0.00339 | -0.00751 to +0.00069 |

### What generalizes

**Product search.** [Wayfair WANDS](https://github.com/wayfair/WANDS/tree/3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5/dataset) uses original queries against product names alone. Fourteen queries have one conflicting product grade each. The table uses the lower grade and includes one query without a positive. All 16,384 assignments yield a compact gain between +0.002426 and +0.002436. The 466 unambiguous queries give +0.00216. A separate comparison removes 16 training matches and one development match by token bag. It leaves +0.00244 on 463 queries. The small gain remains inconclusive.

**Negation.** Full-pool nDCG improved by 0.00896 on [NevIR](https://huggingface.co/datasets/orionweller/NevIR). For a stricter test, each of two questions must prefer its corresponding document over the other. V1 succeeded on 203 of 1,383 pairs (14.68%). Full V2 succeeded on 185 (13.38%) and compact V2 on 184 (13.30%). No comparisons tied. General topic retrieval can improve while both answers become harder to distinguish. We report point estimates only. We do not infer a reliable difference in pair accuracy.

**Long legal questions.** All 50 AILA questions exceeded 32 distinct terms and skipped the [context adjustment](term_native.cpp). Full and compact V2 returned identical rankings. Both lost heavily on statutes and cases. The scores alone cannot establish whether that cutoff caused the loss. The small MTEB [statutes](https://huggingface.co/datasets/mteb/AILA_statutes) and [case documents](https://huggingface.co/datasets/mteb/AILA_casedocs) panels use just 82 and 186 candidates. The two [ReCaRe](https://huggingface.co/datasets/kasys/ReCaRe) panels use automatically derived revision links. Neither showed a clear gain.

**Small pools.** [FinQA](https://huggingface.co/datasets/mteb/FinQARetrieval) and [HumanEval](https://huggingface.co/datasets/mteb/HumanEvalRetrieval) use 380 and 158 documents respectively. The finance interval excludes zero. The code interval includes both gains and losses. Neither experiment establishes performance against a large collection.

The [source pins](b3_external_pins.json), [aggregate scores](b3_panels.json), and [sensitivity checks](b3_sensitivity.json) preserve the evidence. The independent scorer reproduced all scores. An independent scan verified another 72 top tens. The [input stress tests](B5.md) and [deployment repeats](B4.md) address vocabulary dependence, edited text, and service cost.
