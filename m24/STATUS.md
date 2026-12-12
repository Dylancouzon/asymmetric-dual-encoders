# M24. Constella Zero v2

**Keep v1 selected.** [U37](u37.json) gained +0.01547 over v1 in exact mean nDCG@10 on four development tasks. The remaining gap is 0.00453. Repeat the fit independently and check its packed implementation.

The [timed prototype](CODEMAP.md#u31-packed-model) gained +0.01118. It used 166.3 MB of files. Local Qdrant median and p95 changed little with 4× oversampling and rescoring. U37 has different weights and no timing yet.

See [V2 findings](V2.md), [experiment log](LOG.md), [code map](CODEMAP.md), and [instructions](../instructions-m24.md). Historical training screening remains unresolved. No development weights are approved for release. Keep full BEIR for reporting after selection. Freeze the artifact and protocol before fresh confirmation. Leave v1 and the paper unchanged.
