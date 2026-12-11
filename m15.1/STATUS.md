# M15.1 status

**State:** closed 2026-12-11 (owner stopped at eight of 26 towers; the effect was consistent and the goal was the learning).

**Outcome:** serve-time query centering raised all eight fitted tables (mean +0.042 nDCG@10 on SciFact, NFCorpus, ArguAna, SCIDOCS); the gain grows with teacher anisotropy. Centering the teacher lowers it. Centered fidelity predicts table quality; raw cosine does not. Fit-time centering is a no-op for this ridge. Card C34, LEARNINGS L49, `results/m15_1_isotropy.json`.

**Open, not scheduled:** Stella and released Zero v1 untested; larger towers untested; e5-base-v2, e5-base-v1 and gte-base tables fit 0.027-0.049 below E8x (teachers match; cause open, likely the stand-in fit list).

**Reopen with:** `M7_ENCODER=<tower> .venv-mac/bin/python m15src/m15_1_isotropy.py one <tower>` (needs `fitlist` first; the watermark env vars from `work/m15_1/run_all.sh`).
