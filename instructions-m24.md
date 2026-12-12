# M24. Improve the Zero model Qdrant can publish

Dylan opened M24 on December 11, 2026. The release unit is one fixed model for every collection. Build it once at Qdrant. Use query text alone at inference. Keep one 1,024-dimensional vector, one search, and the frozen Stella document encoder. Target the static FastEmbed implementation. Exclude customer training, calibration, vocabulary, and corpus statistics. The earlier collection experiments are archived.

Use the Mac. Run cheap exploratory tests without prior review. Record the method before observations, preserve failures, and keep input and output hashes. Review a credible improvement or new finding independently before relying on it. Follow the evidence, license, and access rules in [CLAUDE.md](CLAUDE.md). Keep two independent reviews before expensive or irreversible execution.

The six public sets and BEIR-15 cannot select or confirm a new model. Preserve all protected surfaces and closed milestones. Before confirmation, preserve the dated registration in Git and freeze the artifact, comparator, fresh data, exclusions, statistic, and decision rule. Keep exact quality separate from deployment cost. Leave v1 and the paper unchanged. No cloud work or publishing.

Read [status](m24/STATUS.md), [experiment log](m24/LOG.md), and [code map](m24/CODEMAP.md).

## Owner target on December 11, 2026

V2 proceeds independently of the paper. Dylan set a minimum average improvement of +0.020. Use absolute equal-weight mean nDCG@10 versus released Constella Zero v1 on the four current tasks for development. Freeze a fresh evaluation suite before confirmation. Individual gains can accumulate. Compare every addition against its immediate predecessor, check repeatability and uncertainty, and measure the combined artifact against v1 directly. Never add gains from separate experiments or promote noise. Consider limitations of the static architecture and ways around them. Keep one publishable model with no online neural inference or customer fitting.

## Architecture scope

Dylan explicitly invited alternatives to token-vector tables. Preserve the existing index and ordinary Qdrant retrieval. Every query encoder returns one 1,024-dimensional vector. No custom server logic, customer fitting, second search, or external reranker. Native Qdrant search parameters are allowed. Count online CPU work separately and compare exact search on the same vectors before interpreting ANN effects.

## Deployment clarification, December 11

Dylan rejects large regressions from Zero v1. Doubling query latency is unacceptable. Model size may grow within reason. Keep median and tail latency, tokenizer plus weight bytes, and process memory next to the exact relevance comparison. Treat the live tree combination as a diagnostic. Prioritize one stock FastEmbed table. Do not infer a numerical owner limit on file size.

### Latency scope clarified by Dylan

Apply the latency constraint to end-to-end retrieval under realistic settings, including overfetch and rescoring. Keep encoder time separate for diagnosis. Reconsider the live rules on this basis. Production concurrency and reranker details are unspecified.

## December 12, 2026. Generalization takes priority

Dylan accepts +0.015 absolute equal-task mean exact nDCG@10 over released Zero V1 if a new model generalizes better. Keep +0.020 for the historical U57 and T1 decisions. This change is prospective. Show how much survives without stored whole-word matches, on unedited unfamiliar queries, and across domains. Report individual losses. Keep unknown formats, noisy inputs, deployment cost, and the original release scope in view. Use FastEmbed main. Keep RepLIQA closed for Nano.

## Closure on December 12, 2026

M24 is closed. Keep these instructions as historical scope. The [handoff](m24/HANDOFF.md) records the decision, limits, and evidence. M27 owns prospective Zero research. No M24 evaluation access or remote reservation transfers.
