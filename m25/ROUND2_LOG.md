# Nano V2 continuation log

## December 12, 2026

Read the first decision and checked the U56 training source, teacher, tokenizer, and 32 verified target shards. Read the original Nano graph and tokenizer. The literature assistants used public papers and guidance only. I checked their reported access against the allowed paths. No transfer, protected or confirmation payloads entered these probes.

A1. The initial manual attention implementation missed mixed batches by 0.00068 despite close single-row agreement. Tracing isolated divergence in the first block. Scaled dot product attention with the Boolean key mask passed the [parity checks](parity.json) on both devices. Retain that path. The trainable module contains 34,392,832 parameters. Keep the conservative published count for deployment budgets.

A2 through A6. Resumed from the first 1,024 rows. Verified the 20,480 pooled representations by shard digest and sampled ORT comparison. [Results](readout.json) show a full-rank joint map. The two-block 12+8 linear span reached at most 0.97190 mean shopping cosine against 0.97771 measured. This bound omits the bias. Check the affine case separately before discarding a branch. Pre-projection regression improved question cosine by 0.00098 and hurt shopping by 0.00004. The split by length hurt both. Only mean layers six and eight passed both source checks. Their shopping cosine gains were 0.000029 and 0.000003. These changes warrant cheap retrieval checks only.
