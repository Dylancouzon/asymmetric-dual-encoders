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

## G4. How much can Stella recover?

Apply three independent diagnoses to the same G2 mixed queries without a dedicated row. First, run the pinned prompted Stella teacher on the original query. This is a diagnostic reference. Never expose its outputs to a candidate. Second, insert spaces at every transition between letters and digits. Sum the normalized V2 vectors of the original and spaced strings, then normalize. Third, remove the average direction of synthetic strings of the same length and starting character class from each unmodified V2 vector. Use 256 uniformly generated mixed strings per bin, seed 20261212, lowercase letters or digits equally likely per position. Exclude the two motivating examples. Subtract the unnormalized mean and renormalize. No fitted data from the four tasks. Verify original paired flags and both tokenizers. Only investigate a static change further if it gains at least 10 hits overall and improves binary nDCG@10 on shopping and one other task. Cap two minutes. No tuning. A positive result needs fresh development replication.

G4 stopped both static variants. The original 128 hits became 123 with spaces and 116 after centering. The full Stella encoder reached 159 with the same documents, including 135 of 247 on shopping. It improved mean binary nDCG@10 on every task, with only two cases on SQuAD. This leaves room in the frozen index. It does not establish that a static model can close the gap.

The first attempt failed before scores with a Transformers attention mask argument error and an MPS exception on exit. Run `m24/identifier_views.py` in the G1 environment. It now calls the pinned `.venv-mac` worker for Stella and removes temporary teacher vectors on exit. Both tokenizers agreed on all prompted inputs.

## G5. Reuse short strings as overlapping features

Can a code longer than three characters reuse the existing table of two- and three-character forms? Test one training-free variant. Gather each contiguous three-character window of a missing mixed code. Average the normalized V2 window vectors. Average that vector with the normalized original V2 vector, then normalize again. Give each window equal weight. Use G2's missing mixed queries and unchanged labels. Exclude the two motivating strings from window calls as a diagnostic precaution. Do not add any rows. This is a representation test with extra encoder work. Apply G4's stop rule and cap at 60 seconds. [Bag of Subwords](https://aclanthology.org/D18-1059/) motivates character windows. This variant reuses vectors from the frozen model.

G5 stopped with 115 hits, including 98 on shopping. The other corpora had one, four, and 12 hits, respectively. Additional lookups did not earn their cost.

Context independently checked G4 and found no essential issues. I verified the access list. It covered shared and repository guidance, instructions-m24.md, and m24/{GENERALIZATION.md,identifier_views.py,identifier_views.json,identifier_probe.py,identifier_probe.json,dict_worker.py,screen.py,quad.py}. No raw data access, network, or project execution. Shopping accounted for 27 of the 31 net extra teacher hits.

## G6. Does the improvement reach the original length class?

Separate two- and three-character mixed identifiers from longer codes on the G2 development sample. The U48 generator enumerates the entire shorter class. Count original single pieces, dedicated V2 rows, and remaining fragmented codes for every lowercase ASCII letter-digit string in that class except the two motivating examples. Validate the exact decoded spelling. Rebuild G2 ordering and partitions and recover paired hits and binary nDCG@10 from its stored flags. Report coverage and literal retrieval separately. Never extrapolate to real query prevalence or relevance. Descriptive follow-up only, one minute.

### G6 results

Every one of the 28,598 tested lowercase mixed codes had a single representation. The original vocabulary covered 35. The expanded model supplied the other 28,563. The generator does not need to know which of these codes a user might search for.

| Fragmented mixed codes in G2 | Pairs | V1 hits | V2 hits | New hits | Lost hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two or three characters | 359 | 77 | 113 | 38 | 2 |
| Longer with a dedicated row | 116 | 42 | 62 | 20 | 0 |
| Longer without a dedicated row | 305 | 128 | 128 | 8 | 8 |

The first group improved on all four development corpora. Even with complete coverage, 246 of those 359 cases missed a literal match in the first ten. Disabling dedicated rows gave 82 hits on those same 359 cases. The larger count of 113 depends on the additional rows. Common aliases and the meaning of a new code require separate evidence.

Run `m24/identifier_windows.py` and `m24/identifier_length.py` in the G1 environment. I verified the saved probe and source hashes, recomputed G3 through G5 counts and nDCG@10 from binary ranks, and reconciled G6 counts against G2 for all three models. The [length receipt](identifier_length.json) includes each corpus separately.

Context independently reviewed G6 and found no essential issues. I checked the access list against the brief. It covered shared and repository guidance, instructions-m24.md, and m24/{GENERALIZATION.md,identifier_length.py,identifier_length.json,identifier_probe.py,identifier_probe.json,term_native.py,generalize.py}. No project code ran and no raw data was read.
