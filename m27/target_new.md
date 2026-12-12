# Can anchor rankings teach reusable term weights?

December 12, 2026. Exploratory component test. Limit the local run to 480 seconds and aim for under 2 GB extra working memory. Keep the M27 FastEmbed pin, V1, and R1 term features and scalar trees. U8 changed the gradient, and G10 refit leaves on commerce labels. This test changes what every term predictor learns from the start. The hypothesis is that local competition among related meanings matters more than matching irrelevant coordinates of the teacher vector.

Use every eighth U54 row, reserving the last 512 sampled rows for diagnostics only. Mine the union of the closest 24 original token document anchors to V1 and 24 to prompted Stella, excluding IDs under 999. The anchors come from the frozen Stella isolated token document probes. No customer or benchmark documents enter fitting. Anchor scores are proxies. [Dubovikov et al.](https://arxiv.org/abs/2607.11465v3) suggest removing row scale, but their candidate lists contain real documents.

Fit three matched pairs of R1 trees. The vector control uses the R1 ridge target. For each query, center the anchor document vectors over the mined list and project both term bases onto them. Regress teacher minus V1 scores in that basis. The scale-free arm first rescales centered teacher scores to the centered V1 norm. This matches direction at fixed V1 scale, a surrogate for Pearson correlation. Set the ridge penalty to one quarter of the mean diagonal of the projected Gram matrix for both anchor arms. Skip constant rows in all fits. Use the R1 limit of 32 distinct interior tokens and unchanged V1 beyond that limit. Check solver residuals, positive affine invariance, and held-out anchor correlation.

Run `sh work/m27/run 480 m27/target_new.py`. Compare each arm against V1 and the two anchor arms against the matched vector fit. Report the scale-free comparison against raw margins. Use exact nDCG@10 and the equal-task pointwise bootstrap in dev.evaluate. Advance an anchor arm only with at least +0.003 versus V1, positive lower endpoints versus V1 and the vector fit, and no loss worse than 0.003 on the four. Keep the exposed long panels separate. Stop for proxy gains alone.

## Result

Stop both anchor arms. The [receipt](target_new.json) records 15,870 training queries, two length exclusions, no constant rows, and 512 held-out U54 diagnostics. The run took 33.9 seconds after imports. Peak memory was not measured. The first 128 and 1,024 training rows took 1.56 and 2.22 seconds including setup. The solver matched augmented least squares on sampled rows. The scale check passed for fixed anchor lists. The six V1 relevance streams matched their references.

| Target | Mean held-out anchor correlation | Four-task change vs V1 | Pointwise 95% interval | Long-panel change vs V1 |
|---|---:|---:|---:|---:|
| V1 | 0.63558 | 0 | | 0 |
| Vector | 0.70518 | +0.00112 | −0.00107 to +0.00326 | −0.00290 |
| Raw margins | 0.72246 | +0.00270 | +0.00063 to +0.00493 | −0.00613 |
| Rescaled margins | 0.71876 | +0.00095 | −0.00109 to +0.00308 | −0.00435 |

Raw margins improved the held-out proxy. Their four-task gain fell below +0.003. Their advantage over vector fitting was +0.00158 (−0.00063 to +0.00392). Rescaling lost 0.00175 against raw margins (−0.00280 to −0.00077). The raw fit lost 0.00477 on Economics and 0.00750 on Psychology. Token anchors do not establish performance on passage-level competition. Reconsider with licensed, multi-domain passage candidates that test those distinctions.
