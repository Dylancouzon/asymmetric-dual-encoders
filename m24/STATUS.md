# M24. Constella Zero v2

**Keep v1 selected.** The development target is +0.020 mean exact nDCG@10. The compact table with packed rules gained +0.00933. A larger model gained +0.01001. Both improved all four tasks. On the laptop with 4× oversampling and native rescoring, the compact model increased median text-to-results time by 8.5% for ten hits and 4.1% for 100. These are exploratory results. The paper and released weights remain unchanged.

Use U19 wp64 plus U20 packed U7 as the working cost reference. Keep U16 union plus U7 as a direct quality comparator. Pure vocabulary growth, synthetic prompts, and pair lookups stopped. Seek improvements that complement whole words. Measure end-to-end overhead. Use the shared Studio only in the isolated environment, keep scores on the laptop, and avoid unnecessary contention.

See [V2 findings](V2.md), [experiment log](LOG.md), [code map](CODEMAP.md), and [instructions](../instructions-m24.md). Recovery of the historical training screen remains unresolved. No development weights are approved for release. Keep full BEIR for reporting after selection. Use fresh domains for confirmation after the artifact and protocol are frozen.
