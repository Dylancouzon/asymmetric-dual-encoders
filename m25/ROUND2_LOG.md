# Nano V2 continuation log

## December 12, 2026

Read the first decision and checked the U56 training source, teacher, tokenizer, and 32 verified target shards. Read the original Nano graph and tokenizer. The literature assistants used public papers and guidance only. I checked their reported access against the allowed paths. No transfer, protected or confirmation payloads entered these probes.

A1. The initial manual attention implementation missed mixed batches by 0.00068 despite close single-row agreement. Tracing isolated divergence in the first block. Scaled dot product attention with the Boolean key mask passed the [parity checks](parity.json) on both devices. Retain that path. The trainable module contains 34,392,832 parameters. Keep the conservative published count for deployment budgets.

A2 through A6. Resumed from the first 1,024 rows. Verified the 20,480 pooled representations by shard digest and sampled ORT comparison. [Results](readout.json) show a full-rank joint map. The two-block 12+8 linear span reached at most 0.97190 mean shopping cosine against 0.97771 measured. This bound omits the bias. Check the affine case separately before discarding a branch. Pre-projection regression improved question cosine by 0.00098 and hurt shopping by 0.00004. The split by length hurt both. Only mean layers six and eight passed both source checks. Their shopping cosine gains were 0.000029 and 0.000003. These changes warrant cheap retrieval checks only.

B1 and B2. Including the head bias raised the 12+8 shopping bound to 0.97300, still below 0.97771. The [retrieval checks](middle.json) stopped both residuals at +0.00026 and +0.00023. Both hurt shopping. This limits these specific fixed projections. It leaves learned representations open.

C1 through C7. Added and smoke-tested a bounded gradient executor. Batch sizes 32 and 64 completed. The next step matched after restoring model and optimizer with maximum output error 4.85e-8. Used the local MPS device with three Torch threads and two tokenizer threads. The smoke checkpoint was temporary. Requested independent reviews of the whole executor before scaling up.

Gradient audit. The first C2 fit gave a gradient norm of 18.06 at batch 64 while C3 gave 0.082. I quarantined the original C2 weights digest and predictions before scoring. Mixed-length CPU checks reproduced the discrepancy at eight and 64 rows. The largest mismatch was the first layer normalization bias. Requesting the input gradient at that operation restored agreement while keeping embeddings frozen. [Checks](gradcheck.json) show a relative error under 0.000035 on both the corrected normalization and full paths. The first draft computed cosine on long float32 arrays and returned an impossible value above one. Use float64 for the reductions. C1 and C3 used 5e9d296. I reran C2 from scratch after this fix.
