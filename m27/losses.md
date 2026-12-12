# Where competition hurts

December 12, 2026. Exploratory diagnostic plan before reading individual flags. Use the four M24 development tasks with equal weight. Keep Economics and Psychology separate. Verify the three private digests, V1 flags, ideal counts, task identities, decoded means, and exact replay flags. Use only existing rank-wise binary relevance. A rank reversal means that a judged hit at rank one gives way to a non-hit, or the reverse. The flags cannot identify a displaced document or distinguish incomplete judgments from irrelevance.

* Extra whole-word access should improve the total R8 score mostly where a dedicated row matches. Check both G1 strata and compare R8 lexical_plus with fallback_plus on identical inputs. This isolates the effect of enabling words, including downstream changes to competition. Compare each with its own lexical parent. Verify flags agree across access settings on misses.
* Poorly specified queries may be sensitive to competition. Use at most three alphanumeric words as a short-context proxy. Separately flag explicit alternatives or constraints using or, vs, versus, between, either, except, without, not, instead, or rather. These are observable cues. Neither measures semantic ambiguity directly.
* Competition may downweight parts of split words, repeated qualifiers, or codes. Count a fragmented query when any original word spans at least three WordPieces, a repeated word when an alphanumeric word of at least four characters recurs, and a code when one alphanumeric run contains both letters and digits. Compare each group with its complement. Also split at 32 distinct interior pieces to check R3 eligibility.
* Define a severe loss as at least 0.30 nDCG lost versus V1. Report counts, rank-one reversals, complete top-ten misses, and recovery in the opposite direction. Split severe R8 losses into those already severe on its parent, those with smaller parent losses, and those that began from parity or better. Check overlap with R3. Compare R3 with the V1 single pass and isolate R8's competition increment. Count worst possible losses of 1.0 separately. Use raw counts for incident analysis, and equal-task means with leave-one-task-out sensitivity for quality. Do not select models on these slices. Treat all cues as associations.

Before calculating the contrasts, add pointwise paired intervals using the 5,000 existing bootstrap draws, by article for SQuAD and by query otherwise. Recompute subgroup denominators on each draw. Skip subgroup intervals for empty strata or fewer than 95% valid draws. Include no-query-text aggregate output only.

Implementation correction before interpreting fragmentation. The initial output had zero fragmented queries across all four. A synthetic test showed blank interior token strings in encode_batch_fast. Resolve IDs through the verified tokenizer before identifying continuation pieces. Retain the original aggregate in private scratch. Add aggregate counts of severe losses recovered by disabling whole words for the R8 lexical comparison. Do not report any individual query's feature combination.

## Findings

**The largest losses usually predate competition.** Across 13,509 development questions, R8 lexical_plus had 265 severe losses and 708 gains of at least 0.30 against V1. The lexical parent already lost at least 0.30 on 197 of those 265 questions. It had smaller losses on seven. The remaining 61 started at parity or better. R3 also lost severely on 33 of those 61. This overlap identifies sensitivity to both forms of competition. The two methods change different bases.

| Four-task raw counts vs V1 | Severe losses | Severe gains | First hit lost | First hit gained | First to complete miss | Complete miss to first |
|---|---:|---:|---:|---:|---:|---:|
| R3 | 98 | 213 | 95 | 173 | 0 | 0 |
| Single pass on V1 | 115 | 251 | 112 | 203 | 0 | 0 |
| R8 without dedicated words | 238 | 487 | 234 | 387 | 0 | 2 |
| R8 lexical_plus | 265 | 708 | 264 | 558 | 1 | 24 |

The V1 single pass reproduced all 98 severe R3 losses and added 17. R3 mostly disturbed the first two ranks. In 92 of 95 first-place losses, a judged hit remained second. R8 lost first place in 231 of 265 severe losses. It lost every top-ten hit in 35. The single maximum loss started below V1 on the lexical parent. Turning off whole words recovered parity or better on 51 severe R8 losses, while 208 remained severe. Incident counts weight SQuAD heavily. It contributed 229 severe R8 losses out of 265.

**Whole-word matches explain much of R8's gain.** Enabling words added +0.01117 (+0.00876 to +0.01373) of the +0.02047 versus V1. The no-word version gained +0.00929. The two versions matched every top-ten relevance flag on 8,934 queries without a word hit. The following changes are equal-task means. R8 competition compares lexical_plus with its lexical parent. The comparison includes all changes caused by enabling words in both encoding and competition.

| Query group | R3 vs V1 | R8 vs V1 | R8 competition | Enabling words in R8 |
|---|---:|---:|---:|---:|
| Word hit | +0.00508 | +0.04219 | +0.00436 | +0.03064 |
| No word hit | +0.00322 | +0.00773 | +0.00444 | 0 |
| Fragmented | +0.00592 | +0.04862 | +0.00647 | +0.02942 |
| Other | +0.00347 | +0.01360 | +0.00396 | +0.00633 |
| Short | +0.00085 | +0.04199 | +0.00073 | +0.02774 |
| Repeated word | +0.00717 | +0.00184 | +0.00587 | +0.00499 |

Competition's gain differed by −0.00007 between word hits and misses (−0.00295 to +0.00293). Fragmentation predicted a larger R8 gain (+0.03502 difference, +0.02265 to +0.04755). The advantage remained +0.02735 or greater when dropping any one task. Short queries showed little evidence of competition gains. The short-versus-longer difference was −0.00376 (−0.00804 to +0.00163). Neither explicit contrast markers nor mixed codes gave a clear difference in competition gains. The markers cannot diagnose actual ambiguity.

Repeated words predicted a smaller R8 gain (−0.02004 difference, −0.03261 to −0.00900). Dropping one task at a time left differences between −0.02386 and −0.01503. Only six ESCI queries had this feature. R8 competition itself showed no clear repeated-word penalty (+0.00157 difference, −0.00466 to +0.00854). Length and topic may confound the associations.

On the separate exposed long panels, R8 lost 0.00759 in Economics and gained 0.02637 in Psychology. Competition alone changed those scores by −0.00343 and +0.00500. Four of the five severe R8 losses were already severe on the lexical parent. R3 made no severe losses there, but only 11 of the 204 queries qualified for its correction. The long panels lack G1 word masks.

Run `sh work/m27/run 180 m27/losses.py` with no prior output at the destination. The [aggregate receipt](losses.json) includes paired intervals, leave-one-task-out ranges, digests, and rank changes. The script suppresses task-level slice outcomes where a group or its complement has fewer than five queries. Verified that correcting token strings changed only the fragmentation analysis, and suppression preserved four-task results and severe counts. Intervals describe query sampling within these exposed tasks. They exclude domain and model selection uncertainty.
