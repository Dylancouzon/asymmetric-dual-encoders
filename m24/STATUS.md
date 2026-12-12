# M24. Constella Zero v2

**Keep v1 selected.** The [U41 joint fit](u41.json) gained +0.01715 over v1 in exact mean nDCG@10 on four development tasks. The gap is 0.00285. The extra gain versus a matched training control remains uncertain. The separate fits differ. Do not choose a seed. U39 did not improve on simpler synthetic groups.

The [timed U40 prototype](CODEMAP.md#u40) gained +0.01538 with 244.3 MB of files. For single top-ten requests the median rose from 0.692 to 0.740 ms with 4× oversampling and rescoring. U41 has different weights.

See [V2 findings](V2.md), [experiment log](LOG.md), [code map](CODEMAP.md), and [instructions](../instructions-m24.md). Historical training screening remains unresolved. No development weights are approved for release. Keep full BEIR for reporting after selection. Freeze the artifact and protocol before fresh confirmation. Leave v1 and the paper unchanged.

The [independent public-input rebuild](u42_replay.json) gained +0.00913. Its evaluation now reproduces without the earlier training artifacts. The grammar correction regressed. U43 and U45 test synthetic groups and compressed word interactions. Keep the D12 development probes out of every build.

[The public U43 model](u43.json) gained +0.01335 versus v1 using title counts for protection. Both shuffles improved on U42. The public build is 0.00665 short. U46 will test matched deletion of a single word in a related context.
