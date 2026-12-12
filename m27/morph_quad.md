# Compress shuffled context into shared piece roles, December 12, 2026

## Before scoring

R7 combined the updated U43 original piece rows, an older isolated spelling fallback and R3. It gained 0.00902 over V1. The first overlap test improved on its mean-only control by 0.00080 but missed its own development threshold. Its fit used no context supervision. Here the main question is whether the synthetic context of a split word transfers to its component roles. Estimate trust in those roles after compression. A contribution can recur across words even when each individual word is noisy.

Use the [M24 inputs and notices](../m24/INPUTS.md) for V1, Stella and the English Wikipedia title inventory. Verify the U43 arrays against the prior receipt. Use all 262,143 alphabetic split words as offline training examples. Retain only the original 30,522 U43 pieces at inference. No expanded row, title count or vocabulary entry can serve as a query key. Keep intact rows fixed. Target each split word's raw U43 vector minus the sum of its current pieces with square-root counts. Scale by the isolated piece sum's norm including specials. Decompose this target into the original correction plus the two independent title-frequency-protected context estimates. Recover the original correction by subtracting U43's pooled context movement from the packed target. This retains final rounding noise. Fit all three with ridge four on piece means, signed half-weight first and last positions, and overlapping lexical substrings as in the first test. Check the small solver against dense arithmetic and verify the pooled target reconstruction. Limit the blocked solves to 24 steps with relative residual below 0.01. Use two pilots.

For each shared coefficient vector, call the two fitted context estimates a and b. Multiply their average by the clipped ratio of four times their dot product to the squared length of their sum. This estimates the fraction of energy in the average that repeats between shuffles. Use zero for an empty row. Apply the U43 finite-population factor. Test the resulting adjustment alone and jointly with R3. Use the same raw norm and original-piece competition as R7. Contrast the joint model with one omitting context and another using U43's single reliability factor for all split words. Compare with R7 joint and fallback using verified packed flags. Do not tune against development outcomes.

Expect shared context to improve both the split fallback and the joint score. Use the M27 executor on the same original four tasks and both exposed long tasks separately. Preserve exact binary nDCG@10, paired grouped intervals and V1 replay. Advance the primary joint arm for a second fit only at +0.010 equal-task mean over V1, a positive lower endpoint over V1, no original task loss worse than 0.003 and a point gain over R7 joint. Require a positive lower endpoint directly against each ablation to attribute a gain to role reliability. Stop otherwise. Cap ten minutes locally and approximately 4 GB of working memory. No release, transfer or latency claim.

## Outcome

Stop. The joint model gained +0.008176 versus V1, below the +0.010 screen. Its paired interval ran from +0.005529 to +0.010848. [The direct comparison](morph_quad_compare.json) put it 0.000843 below R7 joint, with an interval from -0.002341 to +0.000662. Shopping lost 0.004648 against R7 joint, with a paired interval from -0.008078 to -0.001112.

| [Exact nDCG@10 gain over V1](morph_quad.json) | SQuAD | Shopping | Physics | Programmers | Mean |
|---|---:|---:|---:|---:|---:|
| Role reliability without R3 | +0.006539 | -0.002032 | +0.004994 | +0.007046 | +0.004137 |
| Isolated split correction with R3 | +0.011122 | +0.002979 | +0.009613 | +0.014038 | +0.009438 |
| Pooled reliability with R3 | +0.011924 | -0.001564 | +0.009707 | +0.013016 | +0.008271 |
| Role reliability with R3 | +0.011977 | -0.001942 | +0.010357 | +0.012311 | +0.008176 |

The main model lost 0.001262 against the isolated correction and 0.000095 against pooled reliability. Both intervals include zero. Median reliability was 0.976 for means, 0.950 for substrings and 0.968 for edges. Pooled reliability was 0.944. Most fitted roles reproduced the context direction, yet the direction hurt shopping. The joint model lost 0.015162 on Economics and gained 0.015920 on Psychology. The Economics loss already appeared in R7. These two exposed panels cannot certify transfer.

Two pilots stopped before scoring because the reused helper expected a global timer and a narrower index. Set the timer and compact active columns before calling the same solver. The corrected 64-row dense check and 4,096-row pilot passed. The largest full relative solver residual was 0.001324 or less. Run `sh work/m27/run 550 m27/morph_quad.py` in a fresh output location. The corrected run took 93.9 seconds and reached 3,456,122,880 bytes peak process RSS on the Mac. This includes training and development evaluation. The final prototype retains 42,244 active shared corrections in float32 per arm. It has no measured deployment footprint.
