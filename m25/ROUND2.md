# Nano V2, second research round

December 12, 2026. Continue from 15fd46b8806d7f861bdf5bf902ec51610add6b26. Preserve the [first decision](FINDINGS.md) and [rules](../instructions-m25.md). Keep development separate from external transfer, BEIR and the fixed stress panel. Preserve the existing release policy. Never train on benchmark queries or tune on the earlier stress results. No customer inputs, corpus adaptation, extra index, or remote inference at serving time.

## Decision and budget

Can continued learning recover information lost before the published projection? First reproduce the trainable graph from the shipped artifact. Use existing M24 training receipts and M25 loaders. A new training framework is unnecessary. Spend up to 20 minutes on graph parity and up to ten minutes per cheap screen. Use one local process with conservative threads. Restrict Studio use to agreed windows. Stop on a resource guard or parity failure. A move to an expensive run needs two reviews of the complete executor.

The original research targets and loss limits remain unchanged. Only the two old development tasks can inform an initial repeat. Use full document matrices and the same 1,024 query IDs per task, and retain all losses. Reuse paired bootstrap draws and report fit seeds separately. Require direct tests of combined changes. Use no prior transfer task, BEIR input or stress score to select. Fresh confirmation requires an independent registration. Treat this continuation as exploratory.

## R2.1. Locate the bottleneck before training

Use [U56](../m24/u56.json) rows from both licensed sources with balanced deterministic splits. Shuffle each source independently with seed 251213. Use the first 8,192 per source for this screen, the next 2,048 per source for the diagnostic, and leave the rest available. The diagnostic estimates behavior on additional training-distribution strings. It cannot confirm generalization. Use [Nano's layer contract](../m10src/nano10.py) and [the historical recipe](../m13/build_config.json).

* A1. Reconstruct all attention and feed-forward operations from the frozen ONNX constants. Require CPU agreement within 1e-5 on single, mixed, long and boundary cases, and inspect MPS parity separately. Otherwise stop before training.
* A2. Measure how much error lies outside the range of individual projection blocks and their unions. An orthonormal projection of target vectors gives a geometric bound. Use no query labels. Stop a proposed reduction if the bound is below Nano's measured cosine.
* A3. Fit a residual correction on pooled layers 12, 8 and 4 before the head. Compare with the same regression from normalized output. This tests whether normalization or the final map loses predictive information. Use training-only RMS scaling and ridge equal to 0.1 times the row count. Treat unrestricted fits as diagnostics. Never deploy an over-cap correction.
* A4. Test each of mean layer two, mean layer six, mean layer ten, layer twelve CLS, final SEP, per-channel standard deviation and mean absolute deviation as alternatives to the existing readout. This asks whether position or dispersion adds missing information. Use the same train and diagnostic rows. Fit only training residuals.
* A5. Test whether the three head branches predict different errors on short and long strings. Compare a single linear correction against a split at eight non-special tokens. The split is fixed before inspection.
* A6. Compare directions that the current mean pooling discards. Use content-only mean, the difference of special-token and content means, and last-minus-first content token. Keep empty-input behavior defined. Use no serving-time teacher.

Measure held-out change in teacher cosine and in agreement with teacher similarities to disjoint training anchors. These are mechanism tests. Require a positive effect in both sources before pursuing a result for its own sake. A failure does not stop independently motivated learning, ranking or robustness work. Record actual nDCG for viable changes before inferring a retrieval benefit.

## R2.2. Validate the readout screens

December 12, 2026. Add the fixed head bias to each span to obtain a conservative upper bound for the affine map. For B1 and B2, regress the residual on pooled layer six or eight alone. Use the A3 ridge rule and 4,096 rows per source at each original fit seed. These fits add 394,240 parameters with a folded intercept. Measure exhaustive retrieval on both development tasks. Use the original development stops. Cap each at ten minutes. Treat any pass as preliminary until export and independent review.
