# Two agency FAQ pilots. December 12, 2026

Use only publisher-authored English FAQ prose. Credit the [Internal Revenue Service](https://www.irs.gov/faqs) under its [reuse notice](https://www.irs.gov/about-irs/use-of-content-from-irsgov) and the [Consumer Financial Protection Bureau](https://www.consumerfinance.gov/ask-cfpb/) under its [copyright notice](https://www.consumerfinance.gov/privacy/website-privacy-policy/). The IRS permits copying federal employee content. The CFPB places Bureau-created material in the public domain. Exclude other authors, attributed quotes, uncertain ownership, feedback, trademarks, linked content, diagrams, images, and video. Do not imply endorsement. Keep all text, individual outcomes, and hashes private. Use only for evaluation.

These pilots test tax filing and consumer support. Both use edited agency questions. The editorial style and financial vocabulary can correlate results. The [earlier protocol](../m24/TRANSFER.md) identifies IBM Govt but does not establish site independence. Do not inspect that collection. Treat these as exposed government development only. Stella has inherited finance exposure. No overlap certification, training, or confirmation claim.

## Frozen screening method before scoring

Read only direct English category pages linked by the IRS FAQs index except "other". For CFPB, use the 12 published consumer tool topics linked by Ask CFPB. Visit direct English FAQ links in round-robin topic order. Honor robots exclusions. Cap each agency at 200 requests, one per second at most, and 40 MB. Stop on rate limits. Save URLs, retrieval status, and source digests privately. Use prepared publisher HTML snapshots for repeatability. Do not execute retrieved scripts.

Use each IRS accordion question and its answer before ancillary sections. Use CFPB page headings and the answer prose, including the lead. Preserve source order within each answer. Require at least four question words, a question mark, and at least 15 answer words. Exclude duplicated questions in answer text, rights flags, and malformed items. Deduplicate by lowercase alphanumeric question or answer text, retaining the first occurrence in fetch order. Audit uncertain authorship before ranking. Require 80 pairs and at least eight topics per agency. A smaller pilot may diagnose extraction only.

Rank each published question against all retained answers for that agency. Each editorial pairing supplies one positive. Other plausible answers lack judgments. Preserve one fixed document per answer in extraction order. Use offline pinned Stella with no prompt, maximum 512 tokens, MPS float16 and normalized float32 vectors. Verify all encoder and implementation pins. Use FastEmbed main pinned in dev.py. Compare V1, fallback_plus, lexical_plus and original U57 via linear.bind and generalize loaders. Score all document dot products in float64. Resolve ties by ascending document position. Use binary nDCG@10 with equal query weights, separately per agency. Report paired percentile intervals with 5,000 topic-cluster resamples and seed 20261212. Compare both corrections against V1 and U57. Report losses. The pilots can expose regressions but cannot select a successor. Stop on input, loader or identity failures and repair extraction independently of model scores. Allow 14 minutes locally with no paid services.

Acquisition amendment before ranking. The 12 CFPB topic pages linked 82 unique answers. At least three links redirect. Add the direct English FAQs on the Ask CFPB landing page itself in card order after the topic links. Skip redirects and repeated URLs. Many pages omit the optional sharing widget. Use the end of the answer container to bound extracted paragraphs.

Canonical URL amendment before ranking. Twenty-four initial answer requests redirected. One inspected redirect changed the slug while preserving the source ID. Resolve a single same-host canonical path only when its numeric answer ID is identical. Count all HEAD requests under the original cap. Exclude other redirects.

Extraction correction before CFPB ranking. The original link matcher skipped same-host absolute links and a slashless path on the same 12 category pages. Process those omitted answer IDs in round-robin topic order after the existing URLs. Retain the same 80-pair minimum and use no further redirects.

## Reproduction on this private snapshot

All private files live under work/m27/additional. Initial manual requests used the two publishers' robots.txt and FAQ landing pages. These supplied www.irs.gov.robots, www.consumerfinance.gov.robots, irs.html, and cfpb.html. Template checks used IRS /faqs/irs-procedures and CFPB /consumer-tools/credit-cards/ and /ask-cfpb/how-do-i-get-a-free-copy-of-my-credit-reports-en-5/. One independent HEAD checked the CFPB answer slug ending in 329. The private request indexes record all other URLs and acquisition status. [Main acquisition](additional_fetch.py), [canonicalization](additional_redirect.py), and [absolute links](additional_absolute.py) ran in that order. Live sites may change. Use the snapshot for a repeat. [Parsing](additional_data.py) reconstructs the private rows from page digests. [Encoding](additional_docs.py) and [scoring](additional_score.py) refuse to overwrite private outputs. Preserve the private receipts before a separate replay.

For each agency, substitute irs or cfpb as the sole argument. Set umask 077. Run the parser with .venv/bin/python -B. Run the document encoder with PYTHONPATH=m7src and .venv-mac/bin/python -Bu. Run the scoring script through sh work/m27/run 120. Teacher startup reports unused pooler weights. The pinned encoder uses mean pooling and a dense output module. Compare four rows against the 16-row batch and the full set at cosine above 0.999 before accepting documents.

## IRS result

The [100-pair pilot](additional_irs.json) covered 15 topics. V1 reached 0.93558. Both competition variants gained 0.00325 (−0.00859 to +0.01526). Their vectors differed on 49 questions but produced identical nDCG@10 on all 100. Against V1 both improved two questions and worsened two. U57 gained 0.00864 (−0.00768 to +0.02605). Each competition variant lost 0.00539 to U57. The high V1 score and few changed ranks leave little evidence of transfer.

## CFPB result

The [97-pair pilot](additional_cfpb.json) covered 12 topics. V1 reached 0.93477. Both competition variants gained 0.01816 (+0.00405 to +0.03467). The vectors differed on 31 questions but produced identical per-question nDCG@10. Both improved seven questions and worsened none. U57 gained 0.01055 (0 to +0.02347). Each competition variant gained 0.00761 against U57 (0 to +0.01622).

The equal-agency gain for either competition variant was +0.01071. The small pools, common publisher style, and high starting scores limit inference. The two pilots cannot distinguish the competition variants. They do not show a +0.015 gain across fresh domains. Keep them as development diagnostics. The answer pairs identify the publisher's intended article. A relevant neighboring article can still count as a miss. Both topic-group intervals exclude training and selection uncertainty.

## Execution record

IRS used 19 HTTP requests including robots, index and template checks. CFPB used 188 including 26 HEAD requests. Both stayed below 40 MB. The IRS encoder ran for about nine seconds. CFPB took about 18 seconds. Both passed the 4-row and 16-row checks and document identity checks. Neither required external compute. The exact score code independently verified stable ranks by sorting. The private records contain URL-level acquisition logs, filtered question-answer rows, document matrices, script identities, and paired scores. No publisher text appears in the public receipts.
