# M24. Constella Zero v2

**Keep v1 selected.** The strongest supported change is +0.01001 mean exact nDCG@10 across four development tasks. It misses the target by 0.00999. The [local one-tokenizer prototype](CODEMAP.md#u29-local-prototype) reproduces that gain. It needs 240.5 MB of files. Single-request latency was close to v1. Four concurrent requests for 100 hits increased p95 by 23% in a shared Python client. The effect did not repeat in independent clients.

Use the compact table with packed rules (+0.00933) for targeted experiments. Compare meaningful gains with the actual larger model. Perfect coverage by the teacher on development word pairs reached +0.02381. Training dictionaries failed to recover that effect. The teacher diagnostic cannot ship.

See [V2 findings](V2.md), [experiment log](LOG.md), [code map](CODEMAP.md), and [instructions](../instructions-m24.md). Recovery of the historical training screen remains unresolved. No development weights are approved for release. Keep full BEIR for reporting after selection. Freeze the artifact and protocol before fresh confirmation. Leave v1 and the paper unchanged.
