# Generalization after U57

December 12, 2026. New development work only. Preserve the original model and decisions. Never use T1, T2, BEIR, or other protected tests for selection. No changes to document encoding, query API, or the search path.

## G1. What transfers when no word can use a dedicated row?

Use the original four development tasks. Keep all text and judgments. With the frozen D19 model, use a zero-length bucket range for every hash to force all input words through their original WordPieces. Compare lexical vectors with and without the learned fallback. Compare context on and off under the same conditions. Keep the full vocabulary as a third condition with context on and off. Check that V1 and the full V2 replay their packed flags exactly, disabled lookup never emits a word ID, and forced misses leave the original no-hit vectors unchanged. Use the original equal-task paired bootstrap. Report the original natural no-hit group separately using an identical mask for every model. The fallback is a learned sum of pieces and boundary corrections. Removing access to word rows at inference preserves any information learned from them during fitting. This estimates dependence at inference only. Cap two minutes.

## G2. Short identifier retrieval

The M17 findings, M18 use-case review and M19 instructions identify a failure on short fragmented identifiers and abbreviations. Do not reopen the old studies, reuse their queries or credit the two named examples. Use only the four M24 development document corpora and the pinned document vectors. Build two disjoint proxy tasks from standalone ASCII alphanumeric strings of length 2 to 12. Require both a digit and a letter, or an all-uppercase occurrence of a two- to six-letter abbreviation. Require at least two tokenizer pieces, two to 20 documents with the string ignoring case, and no unknown tokens. Exclude s3 and k8s in every case. Sort by SHA-256 and take at most 512 per task and family. Lowercase every query. Mark only literal matches using the same whole-token boundaries. Report top-ten hit rate and exact binary nDCG@10 for V1, V2 and G1 shared pieces. Split by whether V2 has a stored row. No averaging across families or small groups as release evidence. A literal occurrence cannot establish intent, alias understanding or human relevance. No extracted term, document or label goes into fitting. Cap two minutes.

## G3. Reconstruct absent identifiers using shared pieces

For bare, split, mixed ASCII letter-digit queries without a V2 entry, learn one linear correction per WordPiece and boundary. Keep the full model otherwise. Train only from U48 title and enumerated mixed forms and their stored isolated Stella targets. Remove the two motivating spellings before fitting. Predict the difference between the normalized V1 piece sum including the two special tokens and the prompted Stella vector. Use the U42 mean and signed endpoint design, ridge 4, rowwise int8, and one unit of correction added to the normalized V2 query, then normalize. No task input enters fitting. Check G2 mixed misses for exact literal hit counts and binary nDCG@10. Stop on mixed signals or flat retrieval. Only a diagnostic, no promotion or retuning. Cap 70 seconds.

## Findings on December 12

**Keep V1 selected.** G1 shows a transferable improvement on development data. Most of the gain still depends on stored words. G2 shows why this matters for bare identifiers. G3 failed its stop rule.

### G1. What remains without extra words

| Query model | Mean exact nDCG@10 change from V1 |
| --- | ---: |
| Refit original rows | +0.00234 |
| Refit with context | +0.00216 |
| Refit with learned fallback | +0.00535 |
| Refit with fallback and context | +0.00694 |
| Full vocabulary with fallback | +0.01609 |
| Full vocabulary with fallback and context | +0.02079 |

All four development tasks improved when the model used only shared pieces, fallback, and context. The paired 95% interval for that mean gain was +0.00408 to +0.00972. Enabling dedicated words added +0.01385, with an interval of +0.01122 to +0.01662. That accounts for about two thirds of the observed gain. The estimate includes the way each lookup changes segmentation, fallback, and interactions. It cannot establish that the model memorized evaluation data.

On unmodified development queries the equal-task gain was +0.04357 with at least one dedicated word and +0.00733 on the 8,934 queries without one. Coverage and query difficulty vary together. Only the comparison with forced misses holds the input fixed.

### G2. The short-query failure

[The M17 probe](../m17/FINDINGS.md) showed how the tokenizer breaks up identifiers. [M18's review](../m18/REVIEW.md) explained why longer issue text can mask the failure. [M19's instructions](../instructions-m19.md) record the corrected title distribution and the limits of the earlier 16-row attempt. The two motivating examples stay out of G2. A search for one short code can depend entirely on the representation of a generic letter and one or more digits.

Each cell counts queries with at least one matching document in the first ten results. Each row counts query and corpus pairs. A spelling may occur in several corpora.

| Mixed letter and digit queries | Pairs | V1 | V2 |
| --- | ---: | ---: | ---: |
| Dedicated row | 475 | 119 | 175 |
| No dedicated row | 305 | 128 | 128 |

The identical totals hide movement. Among queries without dedicated rows, shopping fell from 110 to 108 of 247. Programming rose from 14 to 16 of 39. Physics stayed at three of 17, and SQuAD stayed at one of two. The proxy measures literal matches. It leaves the question of aliases, meaning, and user intent open. For the separate uppercase proxy, hits rose from 423 to 532 of 742 with a row and from 123 to 134 of 194 without one. The [receipt](identifier_probe.json) preserves hit flags by rank for both families.

### G3. Stop the additive correction

The fit used 68,742 training forms and 7,187 active features. The [paired counts](identifier_fit.json) fell from 128 to 120 across the 305 mixed pairs without a dedicated row. Shopping nDCG@10 fell from 0.24183 to 0.20974. Physics gained one hit and programming lost one. SQuAD stayed flat on hit count. Retire this predictor without tuning it.

### Reproduction and review

Use the D19 environment with FastEmbed main at `0873d9c029ba57d761dd18eaa768d20151a2260e` first on PYTHONPATH. Run `m24/generalize.py`, `m24/identifier_probe.py`, and `m24/identifier_fit.py` in order from the repository root with the project Python. Preserve existing receipts and use a clean checkout with the same assets for a rebuild. The first two accept `verify` to check the saved scores. G3 checks the training shards, probe identity, and baseline counts and ranks.

Context independently reviewed G1 and G2. I checked its access list against the brief. It read the shared and repository guidance, instructions-m24.md, and m24/{GENERALIZATION.md,generalize.py,generalize.json,generalize_groups.json,identifier_probe.py,identifier_probe.json,public_eval.py,term_native.cpp,native_public.cpp,screen.py}. It reported no essential issues. It ran no code and opened no raw inputs. G3 is a negative screen.
