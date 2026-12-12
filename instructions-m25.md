# M25. Nano V2 exploratory research

December 12, 2026. Start at 67de1de9be6bd0db94cca584bf3f2d4ffdaeba5c. Keep the [release policy](m13/RELEASE_DECISION.md), existing paper, and all closed evaluations unchanged. Keep models private.

One English query must return one normalized 1,024-dimensional vector. Keep Stella ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20, the existing document formatting, distance, and index. Require at most 35 million deployed learned parameters including auxiliary components. Use no customer data, corpus fitting, new calls, or extra search stages. Apply [source rules](research/m7-data-licensing.md) and [exclusions](CLAUDE.md) throughout. Exclude FineWeb and use only approved training data. Never open protected material.

## Proposed research criteria

Target +0.010 absolute equal-task mean exact nDCG@10 against current Nano. This is over half the historical clean-four edge over BGE-small (+0.017648) and over four times M9's largest observed seed shift (0.0023). Neither quantity predicts V2 variance. Require a positive lower paired 95% bound, gains on most tasks, and no task below -0.010. Report whether the interval supports the minimum itself. Require positive mean gains for each independent refit. Retain the incumbent on uncertainty. These proposals change no release gate.

On the M5 Pro, require p50 and p95 text-to-top-ten times within 1.15 times Nano at one and four clients. Require at least 90% of Nano throughput and encoding p50 within 1.25 times matched BGE-small. Cap cold load, incremental peak RSS and package bytes at 1.20 times Nano. A single folded projection should need no additional serving work. Preserve binary quantization, native rescoring, 4x oversampling, and ef 256 across models. Treat recall separately. Include total memory and cache caveats. Require export parity with M14 tolerances, including batches and truncation. Confirm provider execution.

## Development screen

Use only the [M24 development](https://github.com/Dylancouzon/asymmetric-dual-encoders/blob/67de1de9be6bd0db94cca584bf3f2d4ffdaeba5c/m24/prepare.py) SQuAD validation paragraphs and US ESCI test titles, binary positives and all their documents. Use the original ID order and resolve score ties by ascending document ID. These are adaptive, training-adjacent proxies. Exclude all BEIR tasks including forums, previous transfer tests, and six public tasks from selection. Select query rows by ascending SHA-256 of the ID, up to 1,024 per task. Reproduce Nano first. Use exhaustive float64 dot products, an independent ranking check, and two nDCG implementations. Bootstrap 10,000 paired draws by paragraph for SQuAD and query for ESCI, seed 251212. Report intervals as descriptive. No training inference from bootstrap draws.

Use [U56](https://github.com/Dylancouzon/asymmetric-dual-encoders/blob/67de1de9be6bd0db94cca584bf3f2d4ffdaeba5c/m24/u56.json) authenticated prompted Stella targets from approved [SQuAD and ESCI training questions](https://github.com/Dylancouzon/asymmetric-dual-encoders/blob/67de1de9be6bd0db94cca584bf3f2d4ffdaeba5c/m24/INPUTS.md). Take 4,096 per source without replacement for each of three independent fits (seeds 25, 26, 27). Reuse one Nano pass per sample. Run all three fits for cheap linear tests. Limit each branch to ten CPU minutes. Compare each variant directly against Nano.

1. A common query direction could reward generic documents. Subtract 0.5 or 1.0 times the training mean before normalization ([centering precedent](m15.1/STATUS.md)).
2. Distillation may leave predictable errors. Regress the unit teacher residual on centered unit Nano vectors with ridge penalties 5 and 50, including an intercept. Compare a mean residual alone. [Query projection precedent](https://arxiv.org/abs/2601.04646).
3. Some coordinates may carry more transferable signal. Apply signed power 0.85 or 1.15 to each query followed by normalization. This parameter-free control tests magnitude weighting, inspired by [query-specific selection](https://aclanthology.org/2026.acl-long.849/).
4. Special tokens may dilute short queries. Reweight CLS and SEP to zero or double their weight in the masked mean. Test the existing token outputs with no new inference.

Stop a variant unless its mean over fits is at least +0.003, both task changes are nonnegative on average, and all three means are positive. Repeat eligible variants on disjoint query rows where available. Require a direct combined test before combining. Choose the cheapest survivor within 0.001 of the best. Keep a failed diagnostic export only to measure compatibility. No claim of equivalence or generalization follows from this screen.

## Transfer and evidence

Reserve RepLIQA splits 3 and 4 as potential new external data, pending exposure and rights checks. Require other independent domains before confirmation. Do not open these payloads during development. Before fresh scoring freeze a dated registration, executable, inputs, exclusion checks, candidate and decision. Require two audited reviews before expensive or irreversible work. Run once. Report missing coverage. A failed development screen stops before confirmation. Report BEIR-15 only descriptively after model freeze, counting CQADupStack once. Never substitute partial coverage or access protected inputs.
