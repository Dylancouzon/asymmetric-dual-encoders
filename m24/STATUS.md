# M24. Constella Zero v2

**Keep v1 selected.** The historical [U50 combination](u50.json) gained +0.019495 over v1 in exact mean nDCG@10 on four development tasks, 0.000505 short. The original training exclusions cannot be verified. U50 is an exploratory comparator.

The [public-input U48 build](u48.json) gained +0.01662. Its [316.3 MB prototype](u49.json) gained +0.01608. [Warm local median](u49_speed.json) for 10 hits with rescoring was 0.712 ms versus 0.757 ms. At four threads and 100 hits p95 increased by 3%.

See [findings](V2.md), [log](LOG.md), [code map](CODEMAP.md), and [instructions](../instructions-m24.md). Keep both builds separate. Development results are adaptive. Freeze a protocol, model and fresh suite before confirmation. Keep full BEIR for reporting after selection. Leave v1 and the paper unchanged.
