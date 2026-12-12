# Overlapping words inside a split spelling, December 12, 2026

## Plan recorded before scoring

V1 can split a word across the root. For example, the string "unreadable" contains both "read" and "able", even if a greedy split hides one of them. Retain the original segmentation. Use all overlapping proper substrings of length at least three that are standalone alphabetic entries in the original tokenizer. Each eligible substring receives weight equal to its length squared. Scale these weights to sum to one within a word. Fit their contributions jointly with the mean of the original pieces. The control fits the piece mean alone. Both predictors use the same target, ridge penalty of four and V1 base. Both use only shared original IDs, with no added whole-word vocabulary. U10 replaced the split. U30 used first and last piece positions. G12 predicted a parent model from character trigrams. Here different splits can contribute simultaneously, and only reusable lexical substrings carry extra weight. R6 instead fits natural questions from byte windows.

Use the verified U42 isolated Stella vectors and alphabetic inventory from [M24](../m24/INPUTS.md). Preserve its notices for English Wikipedia contributors, Stella and V1, including CC BY-SA obligations and inherited exposure caveats. A word target is half the difference between its prompted vector and the mean prompted vector of its isolated pieces. Use the first 131,072 split training words and first 16,384 held words in inventory order. Hold out prefixes whose four-letter SHA-256 integer is zero modulo five. This withholds spelling groups from this fit only. Count support and measure squared prediction error on held words. Check the sparse solver against a small dense reference. Limit each solve to 24 diagonally preconditioned conjugate gradient steps, and require a relative normal-equation residual below 0.01. Use two pilot sizes before the main fit. Stop within 480 seconds locally, with about 2 GB working memory beyond the shared evaluation inputs.

At inference, apply each correction to ASCII alphabetic words of length four to 32 that V1 splits. Weight by the original isolated raw vector norm including specials and the square root of word frequency. Add corrections to the unnormalized query and normalize once. Preserve V1 exactly elsewhere. Use the pinned FastEmbed main comparator and the M27 development executor. Compare each arm to V1 and compare the two arms directly on the original four tasks. Keep the two long panels separate. Report exact binary nDCG@10, equal task means and pointwise grouped paired intervals as in R1. Count affected queries and exposure to fitted spelling groups. No development input enters fitting.

Expect lower held-out error and a positive incremental retrieval effect if overlapping words restore missing meaning. Continue the new mechanism only with lower held-out error, a positive lower paired endpoint over pieces, at least +0.003 mean over V1, a positive lower endpoint over V1 and no original task loss worse than 0.003. Treat +0.010 without extra words as a deeper research signal. Stop otherwise. This development screen cannot establish transfer or deployment cost.

## Outcome

Stop. [The full comparison](morph_new.json) missed the +0.003 floor. Run `sh work/m27/run 480 m27/morph_new.py` from the repository root with fresh output paths. The model fit took 10.64 seconds including preparation. The dense pilot passed. The largest relative residual was 0.0000172. This Python test measured relevance only.

| Exact nDCG@10 contrast | Four tasks | Pointwise 95% interval | Two long tasks |
|---|---:|---:|---:|
| Pieces versus V1 | +0.001393 | +0.000265 to +0.002510 | +0.001959 |
| Overlap versus V1 | +0.002192 | +0.000909 to +0.003510 | +0.001479 |
| Overlap versus pieces | +0.000799 | +0.000201 to +0.001424 | -0.000480 |

Overlap gained 0.002936 on SQuAD, 0.003860 on shopping and 0.002542 on Programmers versus V1. Physics lost 0.000571. Both arms lost on Physics. All long-panel mean intervals include zero.

The held spellings had 14,302 substring matches among 16,384 words, counting each word once. Their mean squared vector error fell 5.9%, from 0.065883 to 0.061995. The four development tasks included 5,215 queries with eligible split words. Of those, 2,886 contained at least one training spelling and 902 contained only withheld prefixes among eligible words. Coverage follows the task order SQuAD, shopping, Physics, Programmers, Economics and Psychology. The full retrieval estimates include seen spellings. A prefix split cannot isolate every related word. Keep these limits separate from any claim about unfamiliar domains.
