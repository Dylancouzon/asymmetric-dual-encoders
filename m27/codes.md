# Can neighboring symbols change what a code means?

## Plan before scoring, December 12, 2026

G3 predicted a correction from pieces and boundaries. G5 averaged known trigrams. Neither let one symbol alter how another votes for a semantic direction. Test a bilinear model. During fitting find four principal directions of isolated piece vectors weighted by training occurrences. Each piece contributes a learned vector times the mean coordinate of the other pieces along each axis. Center and standardize each coordinate, clip to three standard deviations and divide interaction features by two. Pool by piece count. Only a small fixed array of four numbers per original piece and four shared output rows per supported piece are needed for interactions. Forbid a row with fewer than four distinct training strings. The control uses only piece means and signed half-weight first and last roles. The joint model adds the interactions. No feature identifies a complete string or pair.

Use U48 enumerated short forms and additional mixed and numeric title strings from the original loaders. Keep the two historical examples excluded. Preserve [M24 attribution](../m24/INPUTS.md) for English Wikipedia contributors, V1 and Stella, including CC BY-SA obligations and prior exposure limits. Reserve a fifth of families by SHA-256 modulo five before learning the axes. For mixed codes group by all letters with digits stripped. For numbers group by the first two digits. For purely alphabetic short forms group by the first two letters. Keep the same split throughout. No evaluation queries, labels or corpus statistics enter fitting. This is a holdout for the new fit only. Inherited models and the tokenizer can have prior exposure.

Predict U48's half difference between the prompted whole and the mean prompted pieces with ridge four. Test a dense pilot and a second small fit before the main solve. Require a relative residual below 0.01 within 24 diagonally preconditioned steps. Report mean squared vector error by family type on held spellings. Also recover the correct isolated teacher vector from all held strings of that type by cosine, adding twice the predicted correction to the mean isolated vector. Compare top-one accuracy against a mean-only reconstruction and the additive fit. This estimates synthetic identity recovery, not document relevance.

On the R8 fallback with single-pass competition, add each predicted correction times the ratio of isolated raw norm to total raw norm, weighted by square root frequency. Renormalize. Use only split ASCII alphanumeric forms of length two to 32 containing a digit or at most three letters. Reproduce all parent packed flags. Compare both models to the parent, V1 and each other on the four exact development tasks. Record effects on queries containing only withheld eligible families versus those containing any fitted family. Keep both exposed long tasks separate. Use the existing paired grouped intervals. Advance only with a four-task gain above 0.010 versus V1, positive paired lower endpoints versus V1 and R8, no original task loss worse than 0.003, and lower held error than the additive model for mixed codes. Require a positive paired lower endpoint versus additive to credit interactions. Stop otherwise. Cap eight minutes locally.

## Outcome of the first fit

[The exact screen](codes.json) passed. The joint correction gained +0.010767 versus V1 (pointwise paired interval +0.008264 to +0.013286). Its gain over R8 was +0.001472 (+0.000806 to +0.002268), and over additive +0.000300 (+0.000019 to +0.000690). All four original tasks gained versus V1. Economics lost 0.014322 and Psychology gained 0.015433. The parent already lost 0.014883 on Economics. Both corrections tied on the two long panels. These are development results.

| Held type | Count | Mean pieces top one | Additive top one | Interaction top one |
|---|---:|---:|---:|---:|
| Short letters | 3,261 | 2,027 | 2,934 | 2,987 |
| Mixed | 13,941 | 7,519 | 12,307 | 12,455 |
| Numbers | 6,929 | 3,054 | 5,808 | 6,442 |

Only 530 of the 13,509 original queries contained eligible codes. Of those, 429 contained a fitted spelling. All eligible codes belonged to withheld families for 82 queries. Their contribution to the four-task mean was +0.000089 (-0.000071 to +0.000273). Another 448 queries had at least one code outside the withheld families. That group contributed +0.001383. These are population contributions, not conditional averages. Neither the fit nor the score requires an exact code match.

The first run stopped before ranking when a reference assertion treated a tuple of indices as a multidimensional index. Convert it to a list for the reference. Run `sh work/m27/run 405 m27/codes.py` with fresh output paths. The corrected run took 40.7 seconds. All R8 flags and vector streams matched.

## Follow-up before scoring

Retain the fifth of families withheld from fitting. Split the other four fifths by the original hash remainder into groups one and two versus three and four. Refit axes, support and both estimators separately. Compare each joint model with its additive fit and R8. Check whether both gains over V1 exceed 0.010 with positive lower endpoints versus R8. Separately require every code in every development query to use the opposite fit from its family. For the original withheld group, use the first fit. Compare with a matched diagnostic that uses the same side as the family. This assigns corrections independently per code. Require a positive paired lower endpoint over R8 to call retrieval transfer for the new correction. Do not infer independence of the inherited base. Require a positive paired lower endpoint over each additive control before attributing a repeatable gain to interactions. Keep the same exact tasks, long panels and R8 replay checks. Stay within the original eight-minute budget.

## Follow-up result

[Both disjoint fits](codes_repeat.json) passed. They gained +0.010767 and +0.010274 over V1. Their gains over R8 were +0.001472 (+0.000808 to +0.002270) and +0.000979 (+0.000413 to +0.001656). The two fits used 44,811 and 52,301 strings respectively. The original 24,131 withheld forms stayed out of both fits.

When every eligible code used the opposite family fit, retrieval gained +0.001020 over R8 (+0.000457 to +0.001698). The same-side diagnostic gained another 0.000458 (+0.000106 to +0.000875). These results indicate both transfer and an advantage for previously seen families. They do not resolve inherited exposure.

The interaction's incremental effect failed to repeat. It gained 0.000014 and 0.000039 over additive in the two fits. Both intervals include zero. On the opposite-family comparison, the interaction lost 0.000097 to additive (-0.000394 to +0.000178). The additive model alone gained 0.001117 over R8 there (+0.000553 to +0.001778). Keep the shared correction for further testing. Favor the smaller additive fit when cost matters. No fresh-domain claim follows.

Run `sh work/m27/run 200 m27/codes_repeat.py` with fresh output paths. The run took 40.0 seconds. R8 output hashes and packed flags matched on all six tasks.
