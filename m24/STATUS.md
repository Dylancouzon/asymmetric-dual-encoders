# M24. Constella Zero v2

**Keep v1 selected for release.** [U57 terms2](u57.json) reached **+0.020794** mean exact nDCG@10 versus v1 on four adaptive development tasks. The paired interval was +0.017270 to +0.024365. [U56](u56.json) gained +0.021640 before packing. Both U56 training halves passed the development point target.

[U57 warm local retrieval](u57_speed.json) took 0.756 ms median for 10 hits versus 0.749 ms with v1, including 4× oversampling and rescoring. This model uses 507 MB of files and 542 MB of additional private memory. [Run the CPU prototype](CODEMAP.md#u57-and-d18).

See [findings](V2.md), [log](LOG.md), [code map](CODEMAP.md), and [instructions](../instructions-m24.md). Verify exclusions and attribution. Freeze the artifact and fresh protocol before confirmation. Keep BEIR out of selection. Leave the paper unchanged.
