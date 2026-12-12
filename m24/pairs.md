# M24 adjacent token classes

Orderless pairs at half scale led this exploratory run with exact mean nDCG@10 of 0.42346. Ordered pairs reached 0.42254, the 64-row class control reached 0.42240, and released Zero v1 reached 0.42047. ArguAna supplied the orderless pair gain. The other three sets averaged −0.00003 versus Zero v1.

| Correction | SciFact | NFCorpus | SciDocs | ArguAna | Mean | Paired 95% interval for difference vs v1 |
|---|---:|---:|---:|---:|---:|---:|
| Zero v1 | 0.60969 | 0.31263 | 0.16775 | 0.59181 | 0.42047 | |
| Ordered pairs, 0.5× | 0.60565 | 0.31249 | 0.16804 | 0.60398 | 0.42254 | [−0.00036, +0.00455] |
| Ordered pairs, 1× | 0.59857 | 0.31406 | 0.16730 | 0.59930 | 0.41981 | [−0.00408, +0.00286] |
| Orderless pairs, 0.5× | 0.60818 | 0.31333 | 0.16847 | 0.60388 | 0.42346 | [+0.00042, +0.00561] |
| Orderless pairs, 1× | 0.60127 | 0.31402 | 0.16683 | 0.59616 | 0.41957 | [−0.00450, +0.00282] |
| Additive classes, 0.5× | 0.60901 | 0.31340 | 0.16880 | 0.59841 | 0.42240 | [−0.00047, +0.00435] |
| Additive classes, 1× | 0.60513 | 0.31362 | 0.16563 | 0.59569 | 0.42002 | [−0.00396, +0.00308] |

We grouped normalized Zero v1 token rows into 64 classes and fitted ridge corrections on 50,000 cached Stella training vectors. The objective used the component of each teacher vector orthogonal to the frozen Zero v1 output. Encoding sums the correction rows selected by each query, adds them to Zero v1, and normalizes the result. Float32 corrections require 16 MiB for ordered pairs, 8.125 MiB for orderless pairs, or 0.25 MiB for additive classes. Each arm also shares a 30,522-byte token-to-class map.

The intervals resample queries within each set for one fit and compare each arm with Zero v1. The orderless and additive half-scale controls were added after viewing the initial run on these same four sets. ArguAna has disclosed Stella training overlap. The follow-up reproduced all initial scores and intervals exactly. It took 7.97 seconds on the Mac with 1.55 GB peak RSS.

Run from the repository root with a fresh destination for the receipt.

```sh
env OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -l .venv/bin/python m24/pairs.py
```

The shared helper read the released Zero v1 snapshot, the public baseline receipt, the M15.1 fit texts and Stella training cache, and four local public BEIR evaluation caches. [The result receipt](pairs.json) records the exact Stella cache paths and hashes. The runs used local files, with Hugging Face offline mode enabled.
