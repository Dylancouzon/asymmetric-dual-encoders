# M27 final findings, December 12, 2026

**Keep Zero V1.** Two shared-piece models cleared the +0.010 development goal without adding a whole-word vocabulary. Neither justifies opening confirmation. The prospective goal remains +0.015 on fresh tasks. The [M24 decision](../m24/HANDOFF.md) stands.

## Which idea worked?

When several pieces point in similar directions, adding them can give repeated evidence too much weight. Compute the sum of their unit vectors once. For each distinct piece, its dot product with that sum minus one measures overlap with all other pieces. Reduce its weight in proportion to overlap, then apply the original square-root frequency factor. The [implementation](linear.cpp) limits the change for long inputs. This takes linear work in the number of pieces at fixed vector dimension.

The first version solved a small linear system. A [separate replay](competition_check.json) reproduced every relevance flag. Removing the common language direction explained only part of the gain. The [single pass](linear.json) gained +0.00394 over M24's shared fallback and +0.00438 over its whole-word lexical model. On top of the existing U57 trees, its +0.00102 gain had a paired interval spanning zero.

[Shared code corrections](codes.md) added a second benefit. Offline Stella vectors teach pieces how to contribute inside numbers and short identifiers. At inference the simpler model averages learned piece corrections and adds a signed endpoint adjustment. On two disjoint family fits it gained +0.01075 and +0.01023 over V1. Assigning every eligible code to the fit that excluded its family still added +0.00112 over the shared fallback with competition. This controls exposure for that correction only. More complex interactions between symbols improved isolated number reconstruction, but their retrieval advantage failed to repeat.

## What survived packing?

The [nine builds](packed.json) all return one normalized 1,024-dimensional vector. They use the original tokenizer. Lean uses four-bit lexical rows, shared spelling corrections and the additive code model. Joint uses eight-bit lexical rows, code interactions and a character correction. The character model alone trailed V1 by 0.07654. Its residual improved V1, but [the order control](r9.json) left the source of that gain unresolved.

The original four-task mean exact nDCG@10 was 0.67722 for V1, 0.68799 for lean and 0.68894 for joint. The following changes compare each with V1. All panels are exploratory. The [intervals](packed.json) resample queries within tasks, grouping SQuAD by article. They exclude fit variation and model selection.

| Task | Lean | Joint |
|---|---:|---:|
| SQuAD | +0.01052 | +0.01018 |
| US shopping | +0.00381 | +0.00224 |
| Physics | +0.00983 | +0.01609 |
| Programmers | +0.01892 | +0.01839 |
| **Original four, equal weight** | **+0.01077** | **+0.01172** |
| Pointwise 95% interval | +0.00830 to +0.01332 | +0.00827 to +0.01516 |
| BRIGHT Economics, reduced pool | −0.01411 | −0.01860 |
| BRIGHT Psychology, reduced pool | +0.01782 | +0.01198 |
| IRS FAQ, 100 pairs | +0.00295 | +0.00664 |
| CFPB FAQ, 97 pairs | +0.01681 | +0.00831 |

The [agency pilots](additional.md) use short, edited questions and small answer pools. V1 exceeded 0.93 on both. Lean's CFPB result came from six wins and no losses. The equal-agency gain was +0.00988 for lean and +0.00747 for joint. Both intervals include zero. The two domains share a government editorial style. We cannot certify independence from prior data.

On [2,048 matched queries](stress_more.json), lean gained +0.00663 after a transposition and +0.00919 after a deleted space. Joint gained +0.00301 and +0.00319. Joint lost 0.00866 and 0.00848 of its clean advantage, respectively. Both paired intervals for that decline excluded zero. Both models handled pasted boilerplate better than V1, but lost more than 0.15 against their own clean inputs. Synthetic edits may change intent.

## What did deployment cost?

The laptop missed the [85% idle requirement](bench.md). The following measurements come from separate trials under background load on the M5 Pro. Each trial used 22,912 loopback requests with the same Qdrant graph, ef 256, fourfold oversampling and rescoring. We checked the six exact vector streams before serving. Both candidates exceeded the 50 MB model RSS screen. The table gives the increase over each process before it loaded the model.

| Measurement | V1 paired with lean | [Lean](ambient_lean.json) | V1 paired with joint | [Joint](ambient_joint.json) |
|---|---:|---:|---:|---:|
| Package, MB | 32.00 | 38.53 | 32.00 | 76.90 |
| Added RSS, MB | 46.27 | 54.77 | 46.02 | 90.60 |
| Total RSS, MB | 213.01 | 220.89 | 212.84 | 257.06 |
| First vector after imports, ms | 15.18 | 31.26 | 15.81 | 39.27 |
| Development encoding p50 / p95, µs | 32.54 / 43.25 | 23.13 / 36.25 | 31.75 / 42.83 | 44.71 / 74.13 |
| Normal request, one caller, 10 hits, p50 / p95 ms | 0.782 / 0.882 | 0.754 / 0.857 | 0.796 / 0.897 | 0.815 / 0.937 |
| Long request, four callers, 100 hits, p50 / p95 ms | 3.171 / 4.421 | 3.233 / 5.557 | 3.231 / 4.526 | 3.400 / 5.580 |

The largest median overhead was 8.57% for lean and 5.90% for joint. With four callers, long-query p95 rose 20.57% to 25.68% for lean and 21.96% to 23.28% for joint. Both runs recorded zero physical read bytes during startup and the query streams. Hashing can warm the file cache. These observations leave cold reads, timing variation, and low-power hardware unresolved.

## Final follow-up

Lean remains a private research control. Its simpler correction repeated across family splits and retained more of its clean advantage under both typo tests. Joint's larger model has no demonstrated incremental benefit across domains. Neither approach recovers the entire advantage from exact words. The [loss analysis](losses.md) attributes +0.01117 of the larger lexical model's +0.02047 to enabling its word matches.

The [sequential ablation](long_loss.json) on Economics attributed −0.01237 to inherited lexical updates, −0.00233 to the split-word correction, and −0.00018 to competition. Each interval included zero.

[Restoring V1 rows](restore.json) while keeping Lean's other corrections reduced the Economics loss from 0.01411 to 0.00113. The original four-task gain fell from +0.01077 to +0.00694. Programmers lost 0.01190 against Lean. Restoring only common rows gave +0.01064 on the original four. Its change versus Lean was −0.00013 (−0.00098 to +0.00070). Stop here. Keep V1 and leave confirmation sealed.
