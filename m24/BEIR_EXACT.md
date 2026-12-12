# Exact BEIR-15 scoring core

December 12, 2026. Use this core for a descriptive comparison of frozen Zero v1 and v2 on shared Stella document vectors. Keep it separate from candidate selection, confirmation, and the paper. The caller supplies authenticated, aligned vectors and judgments. This module opens no data files and grants no access to historical payloads.

## Ranking

Compare the stored float32 query and float16 document values with a dot product. Promote both to float64. Scan every document in bounded blocks and process query tiles against each block. Set BLAS thread limits in the launcher before importing NumPy. Keep the document vectors in their original row order. When recomputed float64 scores are equal, compare document IDs as strings in ascending order.

Recompute every candidate within `1e-10` of the active cutoff or above it with `math.fsum`. Use the greater of the block's approximate tenth score and the exact tenth score retained so far. Inputs have at most 1,024 coordinates and norm at most two. Products of the original float16 and float32 coordinates are representable exactly in float64. The sum of their absolute values is at most four. The usual binary64 summation error bound is less than `1e-12` under these limits. The cutoff margin covers error in both a candidate and the block's score boundary. Retain only the best 10 exact scores between blocks.

Exclude a document whose ID equals the query ID before it can enter the top 10. The historical M20 implementation fetched 100 with float32 dot products and removed self-matches from that run before scoring. Early masking preserves that exclusion and fills the eligible top 10 whenever the corpus has enough rows. M20 did not explicitly break exact retrieval ties by ascending ID. This comparison uses its own deterministic order and numeric precision. It does not reuse historical query scores.

## Relevance and means

Use raw positive integer gains, as in M20's `pytrec_eval` `ndcg_cut.10`. Discount rank `r` by `1/log2(r+1)`, starting at rank one. Zero, negative, and unjudged labels contribute no gain. Compute the ideal gain from the full judgments, including a self-ID judgment if present, matching M20's run-only self exclusion. Keep all judged queries, including queries with no positive grade. Assign those queries zero, as in M20. T1 instead selected queries with a positive grade. Fail on unmatched IDs and invalid rankings. A missing result slot is an unjudged item with zero gain.

Average paired per-query scores within each physical corpus. Average the 12 forum means to obtain the single CQADupStack row, then give all 15 task means equal weight. Require all 26 physical corpora, both models, matching query IDs, and their expected query counts before reporting a full mean. Retain physical forum means and counts. This core computes point estimates. It does not use benchmark data during its synthetic checks.
