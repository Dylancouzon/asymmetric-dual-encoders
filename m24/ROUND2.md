# Zero second round, December 12, 2026

Keep U57 terms2 frozen. Aim for a new model with at least +0.015 equal-task exact nDCG@10 over V1, with stronger evidence of generalization. A lower threshold cannot promote the earlier candidate retroactively. Keep the product constraints in [instructions](../instructions-m24.md). Use the existing FastEmbed main pin and original four development tasks. Only use legally eligible training inputs. No tuning on T1, T2, BEIR, RepLIQA or fresh confirmation. Freeze any candidate and require independent reviews before a new confirmation run.

Explore failure modes separately. A change must hold up on unchanged queries in each domain. Use the existing grouped paired bootstrap with pointwise intervals as a screen. Seek either a clean gain of at least 0.001 over U57 with positive lower bound, or a robust gain above 0.01 on a stress family with no observed clean loss larger than 0.001 per task. Verify any positive finding on different input patterns, inspect new errors, and measure actual costs before selection. Include length, unknown words, word families, accidental edits and real user intent. Never add gains across interventions. Keep exact retrieval and ANN deployment separate.

## G7. Isolate the effect of the 32-term cutoff

Keep the original text and the existing synthetic pasted messages. Recompile the native encoder with an 80-distinct-term cap and the original flags. Increase scratch storage in the test build and call only on the main thread, with inspection disabled. Verify equality when the original limit did not bind. Compare original, extended, and a third long-input rule which keeps the 16 consecutive words with the greatest sum of lexical norms. Normalize each word's score by its piece count. Use zero for punctuation, and prefer earlier windows at ties. Use the unchanged U57 encoder on that span. This serves as a bounded check on query focus. Apply the span rule only when the original cutoff is exceeded. Recover the original clean and pasted flags exactly. Report separate coverage and any clean regressions. Stop after three minutes. One wrapper cannot justify a release.

G7 recovered all original flags. Both clean changes were zero. On the single pasted template the wide limit gained +0.07116 and the 16-word span gained +0.20764 against unchanged U57. Test other layouts before deciding. The span implementation is a diagnostic and scans the input separately.

## G8. Restore likely typing errors

Use only lowercase ASCII words of length 5 to 24 with no known spelling in the full U57 vocabulary, surrounded by boundaries other than hyphens, dots, slashes, and word characters. For each, try one adjacent letter exchange or one missing space between two parts of at least three letters. Use title counts already in the model. Require 32 occurrences for swaps and 128 per part for a split. Compare each swap by frequency divided by 32 and each split by its minimum part frequency divided by 128. Require a fourfold lead over the next eligible alternative. Leave known names and abstentions intact. Mix three parts corrected to one original V2 unit vector and normalize. Return one vector. This Python prototype tests relevance, without deployment claims.

Compare clean, swap, space and combined with the corresponding U57 control from the earlier paired screen. Verify unmodified rank flags before accepting results. Record edit counts and newly harmed clean queries. Check the rule on other noise and untouched spellings if promising. Cap three minutes.

G8 gained +0.04074 on swaps, +0.01385 on missing spaces and +0.04294 on combined edits. On clean text it touched 214 of 13,509 inputs. There were 21 gains and 28 losses. The equal-task change was +0.00000045 with a pointwise interval of −0.00042 to +0.00046. Shopping lost 0.00033. Identical clean ranks are not guaranteed. No natural traffic claims.

## G9. Challenge the first two results

Freeze G7 and G8. Use a different edit generator for all four tasks, choosing the last eligible word and its first differing adjacent characters. Also delete the first interior letter in the last eligible word. For spaces, join the final two adjacent words. Include three new synthetic message conditions. Put the original question first, put it last, and place it next to a technical signature with unrelated rare words and numbers. Use no markers for the correct passage in inference. Keep original judgments. These are controlled perturbations, with no claim that they preserve human relevance in every case.

Run each input once through U57 and each intervention only on its intended family. For long text test G7 wide and span independently, and a single conservative blend of the original U57 and span unit vectors with equal weights. Compare against the identical U57 inputs, include the V1 long text baseline, and recompute every paired contrast. A long rule must improve each layout without a domain loss above 0.001. General correction must help swaps and spaces and avoid a mean regression over 0.001 on deletions. Stop after five minutes. If selectively useful, retain as diagnostic until natural replication.

Context reviewed G7 and the G8 method. I checked the access list against the brief. It read the shared and repository instructions, instructions-m24.md and m24/{ROUND2.md,long_input.py,long_input.json,repair_input.py,query_noise.py,generalize.py,term_native.cpp,term_native.py,public_eval.py,screen.py}. No code execution or raw inputs. No essential issues. Only one clean query exceeded 32 distinct terms. All 13,509 pasted inputs had 33 to 80.

## G10. Train directly on document ranking errors

Use U4 as a research-only pilot. The US ESCI training cache has Exact versus Irrelevant title pairs. Check its original hashes, exclude any overlap under the stricter M24 four-word screen, and group queries sharing a title vector row in the same half. This is a new diagnostic use of approved training judgments. The cache lacks the historical protected-set screening needed for promotion. Never use the pilot weights in a release.

Keep U57's packed directions and threshold decisions. Fit only the values at the leaves of the two sets of term trees. Use normalized cosine margin logistic loss at temperature 0.05, scaled by temperature squared, averaging pairs within each query and summing queries. Add 0.25 times the squared norm of offsets scaled by the square root of each leaf's training count. Use L-BFGS for at most 40 steps, verify gradients and compare reconstructed directions with native outputs. Run both halves with the opposite half held out and a full fit. Check held-out pair accuracy and mean logistic loss. Require loss improvements in both halves plus the original development advancement rule. Test the full model and its version with disabled extra word access. Stop at five minutes.

### Decisions after G9 and G10

G9's changed edit positions gained +0.05796 on transpositions and +0.01877 on removed spaces. Deletions changed by +0.00008 with an interval spanning zero. All four domains improved on the first two. The 80-term limit improved every domain on all three new layouts. Equal-task gains were +0.19321 with the question first, +0.11479 last, and +0.07890 with a technical signature. The span selector lost 0.23436 with the question last and 0.07146 with the signature. The conservative blend also lost on both. Retire both span methods. Keep the larger context and spelling paths for testing. No test yet demonstrates natural generalization or releases the new model.

G10 split 8,183 screened queries into 4,076 and 4,107, with no shared product rows. Logistic loss improved on both opposite halves, but the full fit changed the mean exact development score by only +0.00029 (−0.00051 to +0.00107). With dedicated words disabled, it added +0.00068 (−0.00018 to +0.00160). Stop. No offsets saved.

For replay use FastEmbed main 0873d9c029ba57d761dd18eaa768d20151a2260e on PYTHONPATH with the project Python, VECLIB_MAXIMUM_THREADS=1 and OMP_NUM_THREADS=4. Run the scripts from the repository root under m24 in order, long_input.py, repair_input.py, challenge.py, and leaf_rank.py. Append verify for score replay. Use a clean output location for rebuilds. The paired .npz files and JSON receipts share each script's stem. The C++ leaf reader is training instrumentation only.

## G11. Unedited queries where spelling changes

Development only. Take the remaining pinned ESCI US test queries after the original 1,024 by SHA-256 of query ID. All these texts were already available to exclude training overlap. Report how often G8 changes them. Take up to the first 512 changed queries with at least one Exact title, in the same hash order. Take all nonempty associated titles irrespective of grade, one per product ID as in U1, and rank the pooled subset exactly. Use the same binary judgments as U1. No automatic typo labels. Compare V1, U57 and G8, with a within-subset paired 5,000-draw bootstrap and win/loss counts. No claim about unconditional effect, fresh domains, or the entire product catalog. Require a positive interval against U57 to retain automatic repair. Otherwise stop this version even if it improved synthetic swaps. Check for losses on case-sensitive names and ambiguous compounds without publishing raw queries.

Cap 5 minutes on local MPS for frozen Stella documents. Verify hashes, document and query alignment, two batch sizes, norm, and the original teacher pin. Persist only a private scratch matrix with a digest and aggregate evidence. Do not touch any fresh confirmation data.

## G12. Learn the difference between whole words and pieces

Use the existing U42 alphabetic title inventory. Assign all words sharing a four-letter prefix to the same split using SHA-256 modulo five. Fit on the first 65,536 eligible training entries, evaluate the first 16,384 from the other prefix groups. Select in inventory order. Fit only the new predictor on those training entries. The frozen V2 parent and its original fallback have seen this inventory. This measures new predictor transfer across prefix groups, without claiming unseen words for the original model or separation of all linguistic families.

Predict the isolated full U57 vector minus the forced-miss vector from normalized counts of overlapping character trigrams including boundaries, with one feature per trigram and ridge 4. Quantize to int8 per row. Check held-out cosine error, then add the predictions to split alphabetic words absent at runtime. Scale their sum by the reciprocal square root of the number of distinct terms. Normalize the result and score with full U57, trim160 and all dedicated words disabled. Check each parent against its frozen ranks. Continue only for a clear positive development gain over the corresponding parent and at least 5% lower mean squared error on withheld prefixes. Stop after five minutes.

G11 failed. G8 touched 1,092 of 21,434 remaining query IDs. On 512 changed queries against 9,352 titles it won 129, lost 121, and tied 262 against U57. The +0.00119 change has a paired interval of −0.00649 to +0.00895. Stop automatic replacement. As a retrospective failure check only, count losses when the edit increases word count, when the original contains uppercase letters, and when the original edited token occurs verbatim in any Exact title. Keep raw queries and titles private. Do not use the subgroups to tune or approve a rule.

G11 audit found 488 of the 512 interventions inserted a space, and no changed query used uppercase letters. In 335 cases an edited token already appeared as written in at least one Exact title. That group included 79 wins and 68 losses. A literal match is not proof of spelling or intent. No raw queries are in the receipt.

G12 reduced mean squared distance to full isolated vectors from 0.22159 to 0.20633 on the withheld prefixes, about 6.9%. Full retrieval gained only +0.00006. Forced misses gained +0.00022 and trim160 gained +0.00027. Every interval includes zero. Stop this predictor.

## G13. Long naturally authored queries

Development diagnostic only. Use [BRIGHT](https://huggingface.co/datasets/xlangai/BRIGHT) Economics and Psychology at revision 8c3fa985016abc6b0e914d82dd01950e0669c0b7 (dataset card CC BY 4.0). Nano confirmed that both are available. Mark both as exposed. Use all original example queries as provided, never generated reasoning or gold answers. Use only the standard short documents. Retain every judged positive and fill to 2,048 documents per domain by SHA-256 order of the other IDs. This makes the local CPU and MPS screen feasible. Scores on these easier reduced corpora are not benchmark scores. Verify all keys, positive coverage and absence of required exclusions. Stop on inconsistencies.

Embed the two reduced corpora with the pinned document teacher and U1 settings. Pin the four source hashes. Use two batch sizes, check resume and overlap, record order, precision and digests. Stop the local GPU job at five minutes, with a deadline of 13:31:45 UTC. Compare V1, U57, the 80-term test, and a bounded alternative for longer texts. Split only above 32 distinct terms. Use non-overlapping groups of up to 32 input pieces, moving boundaries to avoid splitting a word whenever possible. Pool their unit U57 vectors with weights proportional to group size and normalize. Test a fourth V2 variant using wide up to 80 terms and groups above 80. Preserve the original 512-token limit. Report separate ranges up to 32, 33 to 80 and above 80. No selection of task subsets. Require a positive overall paired interval versus U57 with no task loss greater than 0.001 to call a change promising here. No confirmation claims or model promotion.

The G13 reader stopped before encoding because all 103 Economics records use the literal N/A sentinel in excluded_ids. The [dataset description](https://huggingface.co/datasets/xlangai/BRIGHT/blob/8c3fa985016abc6b0e914d82dd01950e0669c0b7/README.md) identifies no exclusions for these domains. Accept only an empty list or the single sentinel after verifying no document has that ID. Do not ignore an actual exclusion. This is a parsing correction before any retrieval.

Papers reviewed G8, G9 and G11 without finding an essential issue. I checked its access list. It read the shared and repository guidance, instructions-m24.md and m24/{ROUND2.md,repair_input.py,repair_input.json,challenge.py,challenge.json,shop_edits.py,shop_edits.json,shop_audit.py,shop_audit.json,long_input.py,public_eval.py,prepare.py,screen.py}. No project execution or raw data access.

Directions found two G13 worker issues during the first embedding pass. A restart after one completed task could fail on its pre-existing manifest. The worker checked its deadline before a batch only. Preserve that version for the record and repeat within the window with both issues fixed. Compare document digests before scoring. I verified its read list against shared guidance, repository guidance, instructions-m24.md and m24/{ROUND2.md,long_docs.py,long_scores.py,long_input.py,generalize.py,screen.py,term_native.cpp,term_native.py,prepare.py}. No execution or raw data.

## G14. Bound the serving cost of 80 terms

Measure the 80-term cap independently of any G13 decision. Use the S4 disk reader with one immutable U57 package and 14.2 MB row cache. Move wide scratch arrays to thread-local memory, reject inspection buffers, and require exact vectors against G7 for the four original development tasks and both G13 panels. Check four concurrent readers. Measure incremental RSS after touching the panel, original development data and longer inputs in fresh processes. Keep process RSS distinct from total cache. No spelling replacement, window selector, retraining or extra table rows.

Reuse the stock D19 loopback server on a disposable copy of the same graph with ef 256, 4x oversampling and native rescoring. Test released V1 and the wide private FastEmbed API with one and four callers, 10 and 100 hits. Use four shuffled passes over each of the original 512 and 204 G13 texts in separate panels. No relevance claims from timing. Verify graph and parameter identity, request counts and all timestamp summaries. Cap at 90 seconds during a Nano quiet window. Report encoder and full-request p50/p95 including long inputs.

G13's corrected worker checks time after each batch and before recording completion. It verifies and reuses already finished tasks. Directions rechecked these fixes in long_docs.py with the three guidance files, with no essential blockers. I audited its reads. A single active call still requires an external timeout for an immediate interruption. Both complete runs finished inside the window in 104.37 and 102.42 seconds of worker time. All 32 document shard SHA-256 values matched between the first and second builds. A second launch of the corrected worker verified both complete manifests. Twelve synthetic query lengths including both boundaries passed. No GPU jobs were left running.

The natural result reversed the synthetic conclusion. Across the reduced tasks, original U57 gained +0.00656 against V1 (−0.00755 to +0.02102). It lost 0.00856 in Economics and gained 0.02167 in Psychology. The extended limit, chunks, and combined rule changed U57 by −0.01063, −0.00548, and −0.01370. All three intervals include zero. The wide-only change affected the 101 cases in the middle length band. Eleven questions were short and 92 exceeded 80 terms. Stop these three rules.

## G15. Transfer the geometry of whole queries

Fit a global low-rank correction to U57 with the verified U54 training questions and their prompted Stella targets. This tests whether shared corrections transfer to unfamiliar inputs, with no new lexical entries or per-token decisions. Fit the residual after centering input and target, with ridge equal to one tenth of the mean diagonal of the input Gram matrix. Use the first 32 singular directions of the whitened cross covariance for minimum regularized prediction error at fixed rank. Compare the mean residual alone and the full correction. Include independent even and odd fits, with their own means. Each model adds one constant vector and at most 65,536 multiply-adds per query, with no activation or neural encoder. Compare the combined fit on G1 forced misses and report the natural no-hit subset separately. Require both half fits to improve and the full fit to clear the clean advancement rule. Stop after four minutes. A teacher-fit gain alone cannot qualify a candidate.

### G14 measurement

The guarded launch ran at 13:32 UTC during Nano's confirmed quiet window. An external process-group watchdog enforced the deadline at 13:33:26. The timing process completed in 23.49 seconds. All 22,912 request timings replayed. The unchanged graph contained 57,638 FiQA vectors. The two query panels are unrelated to its judgments. This is a warm loopback cost measurement. The wider private reader matched G7 on all 13,713 texts. Median incremental RSS after this stream was 42.71 MB, with 207.13 MB total process RSS. This includes Python and all input strings in the baseline. Cold file-cache behavior remains unresolved.

| Panel, one caller | V1 encoder p50 / p95, ms | Wide encoder p50 / p95, ms | V1 request p50 / p95, ms | Wide request p50 / p95, ms |
| --- | --- | --- | --- | --- |
| Standard, 10 hits | 0.048 / 0.072 | 0.074 / 0.147 | 0.719 / 0.813 | 0.759 / 0.908 |
| Standard, 100 hits | 0.069 / 0.090 | 0.086 / 0.159 | 1.417 / 1.522 | 1.435 / 1.558 |
| Long, 10 hits | 0.175 / 0.384 | 0.411 / 0.959 | 0.870 / 1.097 | 1.123 / 1.678 |
| Long, 100 hits | 0.201 / 0.395 | 0.431 / 0.986 | 1.565 / 1.766 | 1.822 / 2.362 |

See [the full timings](wide_cost.json) for all four-caller cells. On the long panel the single-caller median request rose 29.14% and the p95 rose 52.95% at 10 hits. This reinforces the decision against raising the limit without new evidence. This comparison includes loader and model differences relative to V1. It cannot isolate the cost of changing the limit alone.

Context recomputed G13 scores from all ten sets of rank flags. I verified its read list. It read the shared and project instructions, instructions-m24.md and m24/{ROUND2.md,wide_cost.py,wide_memory.json,long_input.py,long_scores.py,long_scores.json,long_docs.py,row_io.py,row_slots.py,row_slots.h,row_test.py,fastzero_timing.py,native_timing.py}. The reviewer flagged the need for external enforcement of the timing deadline before execution. No project execution or raw data access.

G15's joint correction lost 0.00025 versus U57. Applying it to forced misses added +0.00025. Both intervals included zero. The natural no-hit subset changed by +0.00028, with losses on shopping and physics. Stop this approach.

## G16. Reduce precision while preserving every word

Keep every word and the original term cutoff. Compare the full U57 package to three fixed variants. Compress only the second direction, only the lexical residual, and both together. For each block of 64 residual coordinates, keep the sign and the mean absolute magnitude of the decoded two-bit values times the old scale, rounded to float16. Leave projection coefficients intact. Reconstruct the signed residual as a two-bit representation using only the two middle codes for this development test. Verify that the one-bit and reconstructed coordinates agree, keep the unmodified U57 rank flags as the paired control, and retain deployment and quality conclusions separately. Use the same four development tasks. Report exact payload differences. Require mean development loss at most 0.001 versus U57, lower paired bound above −0.002, no task loss over 0.002 and at least +0.015 over V1 to warrant a physical build. Prefer the smallest passing payload. This is a cost screen only. It cannot establish improved generalization. Cap four minutes.

G16 passed only for compressing the second direction. It saved 82,313,600 payload bytes and changed U57 by −0.00009 (−0.00030 to +0.00009). The lexical signs and both signs lost 0.00211 and 0.00220 respectively. Do not compress the lexical residuals.

## G17. Can the two directions share the same row?

Test the limiting case before building the reader. Keep the full vocabulary and original lexical math. For every extra term set the second vector equal to the first before the final normalization. Leave base token directions intact. Compare to U57 and G16 using the original four tasks. Apply the G16 gate. Prefer this smaller package only if it clears the same gate. Cap two minutes. A G17 failure means building the passing G16 package, with no search over quantizer settings.

G17 passed the cost screen. It gained +0.020014 on development versus V1 (0.01650 to 0.02350), losing 0.000780 versus U57 (−0.001334 to −0.000290). The loss is measurable and the mean clears the screen by only 0.00022. The 0.00143 loss on shopping was the largest task loss. Do not transfer the original external result.

## G18. Build a private G17 package

Remove the second-direction residual, projection and step arrays for extra words, preserving the original vocabulary. Apply S1's exact split packing to all static features. Keep columns 0 and 4 unchanged, with little-endian split bin codes for the other 21 columns stored together per row. Verify every static threshold decision. Restore unit vectors using the first direction. Preserve S4 row caching, 32-term limit and one private immutable checkpoint per process. Test only local trusted Mac assets.

Require exact vector parity with the simulated single-row model on the original four tasks, both long panels, and edge cases, with rank parity on the original four tasks. Run a four-thread parity test. Report natural no-hit and hit subgroup differences versus V1 and U57, measured package size and three fresh RSS snapshots. Check the same two timing panels as G14 with an external whole-group deadline, including 4x oversampling and rescoring. No release claim. Stop if representation or concurrent replay differs. Cap local build and validation at three minutes and timing at 90 seconds.

Papers checked G14 and G16 to G17. No essential issue. I verified the access list against the brief. It read the shared and repository guidance, instructions-m24.md, and m24/{ROUND2.md,sign_rows.py,sign_rows.json,shared_row.py,shared_row.json,generalize.py,term_native.cpp,wide_cost.py,wide_cost.json,wide_memory.json,public_eval.py,fastzero_timing.py}. It inspected only array metadata for wide_cost_long.npz and wide_cost_normal.npz. No project execution or raw data access.

### G18 results

The [private Mac package](compact_build.json) weighs 302,326,508 bytes versus [506,596,330](d19.json), a 40.3% reduction. The model retains all 514,460 extra terms. The build checked 406,011,590 feature comparisons. [Validation](compact_check.json) reproduced the simulated vectors and development flags. All 724 concurrent checks passed. After the stream, the median of three fresh processes added 40.83 MB of RSS (40.52 to 41.12 MB). The median total was 204.52 MB including Python, dependencies, and input strings. These are snapshots. They give no guarantee about cold reads, peak use or a deployment on a smaller machine.

On queries without any extra term the compact and full models scored identically. The compact model gained 0.00733 over V1 on that subset, averaging the four task means. On queries with a hit it gained 0.04157. The subsets differ in content. The distinction is descriptive and cannot identify the effect of the extra terms alone.

[Warm loopback timings](compact_speed.json) used G14's query order and graph configuration. Nano confirmed a quiet window on December 12. A process-group timeout enforced the end at 13:41:26 UTC. All 22,912 timings replayed. Each cell pools four shuffled passes. The server used native 4x oversampling and rescoring. These requests end at Qdrant's response. They exclude any application reranker.

| Panel | Callers | Hits | V1 p50 / p95, ms | Compact p50 / p95, ms |
| --- | ---: | ---: | ---: | ---: |
| Standard | 1 | 10 | 0.707 / 0.778 | 0.749 / 0.870 |
| Standard | 1 | 100 | 1.427 / 1.487 | 1.434 / 1.542 |
| Standard | 4 | 10 | 1.434 / 2.645 | 1.454 / 2.376 |
| Standard | 4 | 100 | 2.695 / 4.329 | 2.554 / 4.239 |
| Long | 1 | 10 | 0.847 / 1.048 | 0.848 / 1.079 |
| Long | 1 | 100 | 1.537 / 1.722 | 1.541 / 1.787 |
| Long | 4 | 10 | 1.724 / 2.422 | 1.869 / 2.917 |
| Long | 4 | 100 | 2.801 / 3.932 | 2.859 / 5.142 |

Long queries with four callers had 20.4% and 30.8% higher p95 at 10 and 100 hits. Treat this as a risk to retest across processes. A single warm run cannot establish a stable penalty.

Directions found no essential blocker for this private package. I verified the access list. It read shared and project guidance, instructions-m24.md and m24/{ROUND2.md,compact_zero.py,compact_build.json,compact_check.py,compact_check.json,shared_row.py,shared_row.json,term_native.cpp,term_native.py,row_io.py,row_slots.py,row_slots.h,fastzero.py,wide_cost.py}. No execution or raw inputs.

## G19. Check compression on the three existing challenge panels

Freeze the built G18 reader. Run unmodified inputs in G11 and both G13 panels with the same vectors and judgments. Require exact V1 and U57 rank flag reproduction. Compare the compact reader with both controls on each panel separately. Report exact nDCG@10 and pointwise percentile intervals using 5,000 paired query resamples with seed 20261212. No new selection, aggregation or confirmation. Cap one minute.

### G19 results

[Both controls replayed exactly](compact_panels.json). The changes are small compared with uncertainty on these selected development queries. Each task uses a reduced corpus. The shopping panel contains queries selected by G8's spelling rule. The model receives each original string.

| Panel | Queries | V1 | U57 | Compact | Compact minus V1 (95%) | Compact minus U57 (95%) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Shopping | 512 | 0.73687 | 0.74083 | 0.74082 | +0.00395 (−0.00208 to +0.00990) | −0.00001 (−0.00069 to +0.00070) |
| Economics | 103 | 0.38218 | 0.37362 | 0.37362 | −0.00856 (−0.02747 to +0.00957) | 0 (0 to 0) |
| Psychology | 101 | 0.42301 | 0.44468 | 0.44468 | +0.02167 (−0.00038 to +0.04431) | 0 (0 to 0) |

Zero observed differences in paired scores give a zero-width empirical interval. This cannot establish population equivalence. These observations give no reason to promote a new candidate for generalization.

Context independently recalculated the G18 request and encoder percentiles, pass data, throughput, permutations, and RSS. Both four-caller long p95 increases occurred in every pass. No essential finding. I checked the access list. It read shared and project guidance, instructions-m24.md and m24/{ROUND2.md,compact_check.py,compact_check.json,compact_speed.json,wide_cost.py,fastzero_timing.py,native_timing.py,row_test.py,compact_speed_long.npz,compact_speed_normal.npz}. Standalone NumPy only.

## Decision

Keep the 302 MB package as a private storage option. Keep V1 selected for release. Compression retained the vocabulary dependence and the 32-term cutoff. None of the tested interventions reliably improved generalization on unmodified inputs. Reconsider after a candidate improves ordinary retrieval on unseen words or long questions without the measured tradeoffs. Freeze it before new confirmation. Check cold starts, peak use on small devices, repeated concurrent tail latency, and all [release requirements](INPUTS.md) before shipping. The BEIR rebuild remains separate.

## G20. Benchmark the compact package on noisy queries, December 12

Freeze G18 by its [build hashes](compact_build.json). Use the unmodified private FastEmbed reader. Test every G9 input against released V1, U57 and G18 under identical corruption. Reuse the original four development corpora and judgments. Recreate all G9 input digests and U57 rank flags, and V1 flags where previously measured. Include every original query, even if an edit cannot apply. Require clean G18 and V1 rank replay. Score each of the six conditions separately with equal task weight, exact nDCG@10 and the original paired grouped bootstrap. Report losses. Do not pool across conditions or fit a rule. Cap five minutes. These synthetic strings cannot measure natural error prevalence or certify generalization. No external or protected access.

### G20 results

[The compact reader](compact_noise.json) reproduced clean G17 and all G9 controls available for comparison. The same 13,509 queries appear in each condition. Scores below are equal-task means. The paired changes use unrounded scores. Both model comparisons use the same modified inputs. The clean comparison with U57 comes from [G17](shared_row.json).

| Input | V1 | Compact | Compact minus V1 (95%) | Compact minus U57 |
| --- | ---: | ---: | --- | ---: |
| Original | 0.67722 | 0.69723 | +0.02001 (+0.01650 to +0.02350) | −0.00078 |
| Swapped letters | 0.57225 | 0.59279 | +0.02054 (+0.01672 to +0.02444) | −0.00101 |
| Deleted letter | 0.58975 | 0.61022 | +0.02047 (+0.01659 to +0.02424) | −0.00123 |
| Missing space | 0.61976 | 0.63272 | +0.01296 (+0.00954 to +0.01656) | −0.00063 |
| Question first | 0.21982 | 0.25591 | +0.03609 (+0.02933 to +0.04282) | 0 |
| Question last | 0.21982 | 0.25591 | +0.03609 (+0.02933 to +0.04282) | 0 |
| Technical signature | 0.07155 | 0.07255 | +0.00100 (−0.00212 to +0.00414) | 0 |

Both versions lose substantial quality after a typing error. The compact model preserves its advantage over V1 on swaps and deletions. All four tasks improved over V1 in those two conditions and with a missing space. Each of those three conditions lost ground to U57 on every task.

In all three message layouts every query exceeded 32 distinct terms. [The encoder](term_native.cpp) returns the initial pooled vector at that limit. The two V2 variants share that computation. For each model the top-10 relevance flags matched between question-first and question-last on every query. Count this pattern once when interpreting the evidence. The technical signature produced losses versus V1 on Physics (−0.01038) and Programmers (−0.00249). A positive average can hide poor absolute retrieval for both models. Keep the release decision unchanged.

Context independently checked the point differences, existing control flags, hashes, and matching front and back relevance flags. No essential issues. I audited its access list. It read shared and repository guidance, instructions-m24.md, and m24/{ROUND2.md,compact_noise.py,compact_noise.json,compact_noise.npz,compact_check.json,compact_build.json,challenge.py,challenge.json,challenge.npz,public_eval.py,compare.py,screen.py,term_native.cpp,shared_row.json,shared_row.npz}. It used standalone NumPy on the receipts and reviewed the bootstrap code. The main verifier replayed the intervals. The reviewer had no access to grouping inputs.
