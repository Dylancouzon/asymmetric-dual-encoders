# Start here. Constella Zero after M24

**Your job is to find a better general-purpose Zero for Qdrant to publish.** Dylan wants you to go wide across architectures, go deep on credible mechanisms, and invent things we have never tested. Work autonomously. Run experiments, keep a durable record, and stop weak branches. The job is open. P0 checked the environment only.

Use `m27-zero-architecture`. Read [the mandate](../instructions-m27.md), [M24 closeout](../m24/HANDOFF.md), [current status](STATUS.md), and [code map](CODEMAP.md). The [HTML comparison](../m24/COMPARISON.html) explains the models and their failures. Use [the log](LOG.md) to resume from the last actual decision.

## What success means

One model, built once, must serve unfamiliar collections. A user supplies arbitrary text and gets one vector for the existing Stella index. A standard Qdrant request does the rest. The model must tolerate short codes, unedited queries, typos, pasted messages, and long inputs on low-power hardware. Preserve the serving and evidence boundaries in the mandate.

Aim for at least **+0.015 absolute equal-task mean exact nDCG@10 against released V1** on genuinely fresh tasks, with credible generalization. Preserve the prospective engineering screens of 50 MB added RSS and under 10% median end-to-end overhead. Expose regressions and uncertainty. The old +0.020 decision remains closed.

## How to start the first round

1. Verify the controls with [P0](CODEMAP.md#check-the-starting-point). Inventory licensed training inputs and exposed domains. Reserve a separate set of fresh domains before fitting. Keep confirmation content sealed.
2. Draft independent hypotheses before consulting the examples below. Ask lower-cost research agents to find recent primary work, nearest prior art, and counterexamples in parallel. Have at least one line of inquiry start from the product constraints alone. Give agents exact files and exclusions. Log their sources and access. Keep other Orca sessions quiet unless there is real contention.
3. Compare each idea with M24's [closed directions](../m24/V2.md#which-directions-did-we-close), [later attempts](../m24/ROUND2.md), and [older failures](../research/m17-m19-postmortem-2026-09-13.md). Explain the new information or capability it introduces. A different seed, width, threshold, or file format belongs to the same experiment family.
4. Build a broad first round. A useful starting scale is six to ten materially different hypotheses, with several invented from first principles. Use that range for planning. Judge the round by the mechanisms tested. Include a representation that can generate a new vector direction without an exact word match. Include a serious challenge to lookup-based inference itself.
5. For each hypothesis, state what V1 cannot express, why this might fix it, and what measurement would disprove it. Use an algebraic check, synthetic counterexample, or licensed development diagnostic before building a large system. Check the actual retrieval endpoint early. Bound the time and compute before starting.
6. Pursue credible signals through mechanism checks, ablations, repeated fits where relevant, held-out domains, and a packed end-to-end build. Compare variations with their parent and V1. Report the combined build directly. A larger file or slower query path must justify itself in measured user value.

**First high-value challenge.** Try to beat V1 without adding a dedicated whole-word vocabulary. A repeatable +0.010 on development would merit a deeper round. This is an intermediate research signal. M24 reached +0.00694 by disabling word matches after training. Fit a fresh model without those entries to answer a different question. Keep the original WordPiece tokenizer as a control. Alternatives remain open.

## Leads to challenge after independent ideation

These leads are optional. Spend most of the exploration budget on new mechanisms. Replace these leads when evidence suggests a better question.

| Question | Why the obvious version is weak | A decisive comparison |
|---|---|---|
| Can the encoder add information beyond reweighting familiar vectors? | A [teacher-assisted diagnostic](../m24/V2.md#would-two-weights-per-query-close-the-remaining-gap) on U56 gained only +0.00142 by rescaling two sums. The perpendicular component alone gained +0.01270. | Test whether a new mechanism predicts useful directions on unseen word families. Keep the teacher offline. Treat teacher access as a diagnostic only. |
| Can a small correction know when to leave V1 alone? | A fixed blend can hide losses. Exact vocabulary coverage varies by domain. | Compare learned, query-only decisions with fixed blends and unchanged V1. Hold entire domains out and measure bad decisions. Never dispatch by customer or domain. |
| Can unseen codes acquire meaning compositionally? | G3 and G12 improved isolated approximations or failed retrieval. Generated short forms helped covered codes only. | Withhold complete spelling families during fitting. Test aliases, code fragments, and true relevance separately from literal matches. |
| Can order or a local edit reverse the ranking of two nearly identical documents? | Ordered word classes and broad phrase tables already struggled. Full-pool retrieval can hide a polarity error. | Use unseen, counterbalanced minimal pairs on development. Require both directions to be correct. Test unrelated authored queries for collateral losses. |
| Can training predict which documents will change rank across domains? | M24's ranking gradients, leaf-only refit, and better teacher approximation gave weak or inconsistent retrieval gains. | Change the supervision or hypothesis class materially. Compare against matched teacher-only and ranking controls. Leave entire domains out of the fit. |

## Data boundaries

| Role | Handling |
|---|---|
| Original development | SQuAD validation, US ESCI test subset, and the original reduced Physics and Programmers forums. Use the existing development loaders only. Keep the latter two distinct from the full BEIR tests. |
| Exposed diagnostics | M24 edited queries, code proxies, additional ESCI queries, BRIGHT Economics and Psychology, and prior milestone screens. Preserve use restrictions. They cannot demonstrate fresh transfer. |
| Retired tests | T1 covers IBM MT-RAG Cloud and Govt plus GutenBench. T2 covers Onyx EnterpriseRAG-Bench. Keep both closed, including the failed join and sensitivity analysis. Read aggregate reports only. |
| Known benchmarks | The public six, BEIR-15, all B3 tasks and forums, Wayfair WANDS, FinQA, HumanEval retrieval, NevIR, AILA cases and statutes, and both ReCaRe tasks are unavailable for M27 selection or confirmation. B5 edits inherit this status. |
| Protected and shared scope | Never read historical FEVER, DBpedia-entity, CQADupStack Android or English inputs, untouched files, reserved judgments, work/m9reserve, or M18/M19 confirmation data. Preserve RepLIQA for Nano. Cross-check M25/M26 public exposure records before declaring any suite fresh. Do not assume a different split or mirror is independent. |
| New sources | Check terms, provenance, domain and family overlap, duplicate query groups, IDs, and label consistency. Distinguish commercial fitting rights from evaluation rights. Keep genuinely untouched confirmation content behind a reviewed executor. |

Use [the project rules](../CLAUDE.md) for all access. Every agent brief must list exact permitted files, forbid recursive searches and protected reads, and request an access list. For review, state the goal and request essential findings only. Review tangible results independently. Require two independent reviews before expensive or irreversible execution.

## When a candidate survives

Freeze bytes, hashes, splits, comparator, metrics, exclusion and failure rules, paired uncertainty, and deployment gates before opening fresh evaluation. Test integrity on synthetic fixtures. Treat missing documents or conflicting IDs as data failures. Preserve the original attempt. Never repair a benchmark by looking at winners.

Report exact retrieval first. Separately measure stock Qdrant with matched indexing and native search settings. Start with [B4](../m24/B4.md) for comparability. Measure disk, real process memory, cache sensitivity, startup, one and four callers, short and long requests, and both 10 and 100 hits. Confirm target hardware behavior before a low-memory claim.

Leave a runnable private artifact if justified. Write the strongest result, repeatability, individual losses, deployment cost, and precise blockers. If every mechanism fails, publish nothing. Record what failed, what remains unknown, and which observation could change the decision.
