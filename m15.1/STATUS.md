# M15.1 status

**State:** complete 2026-12-11 (all 26 towers plus released Zero v1).

**Outcome:** serve-time query centering raised 24 of 26 fitted tables (mean +0.053 nDCG@10 on SciFact, NFCorpus, ArguAna, SCIDOCS; +0.042 against the published tables). Teacher centering lowers the teacher. Centered fidelity predicts retention; raw cosine does not. Teacher-to-table rank agreement rises from +0.20 to +0.50. Released Zero v1 (trained) does not gain. Card C34, LEARNINGS L49, `results/m15_1_isotropy.json`, `results/m15_1_released_zero.json`.

**Open, not scheduled:** eight refit tables fall 0.02-0.05 below E8/E8x (teachers match; likely the stand-in fit list).

**Reopen with:** `.venv-mac/bin/python m15src/m15_1_isotropy.py fitlist`, then `work/m15_1/run_all.sh`.
