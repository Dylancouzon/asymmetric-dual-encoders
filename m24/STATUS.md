# M24. Constella Zero v2

**Keep v1 selected.** The [packed prototype](CODEMAP.md#u31-packed-model) gained +0.01118 in exact mean nDCG@10 on four development tasks. It used 166.3 MB of files. The measured local Qdrant requests showed little change in median or p95 latency with 4× oversampling and rescoring.

[U32](u32.json) reached +0.01314, still 0.00686 short. The extra gain over U30 remains uncertain and confined to the forums. Test whether preserving natural query behavior improves the tradeoff. This combination has no deployment timing yet.

See [V2 findings](V2.md), [experiment log](LOG.md), [code map](CODEMAP.md), and [instructions](../instructions-m24.md). Recovery of the historical training screen remains unresolved. No development weights are approved for release. Keep full BEIR for reporting after selection. Freeze the artifact and protocol before fresh confirmation. Leave v1 and the paper unchanged.
