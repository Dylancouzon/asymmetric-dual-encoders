# M27 experiment log

## P0. Handoff check, December 12, 2026

Question. Does the FastEmbed main revision available at handoff reproduce all three M24 query encoders? Use 6af49850e422221ecebdd6c46c83de458e6442ea in a separate local checkout. Keep the historical M24 environment intact. Verify the three imported FastEmbed source hashes and M24 assets before inference. Load only the four previously exposed development tasks. Verify vector and input identities, query order and counts. Compare every float32 query vector stream against the saved V1 and U57 digests in D19 and the G18 digests in compact_check.json. Stop on any mismatch or after two minutes. No evaluation data outside development, new ranking, fitting, or latency claims.

### P0 result

Passed on the local Apple silicon Mac. The FastEmbed source hashes used by D19 matched. All 12 model-by-task float32 streams matched byte for byte. SQuAD had 10,570 queries, US ESCI 1,024, Physics 1,039, and Programmers 876. All 13,509 original query IDs were in order. This checks compatibility only. Carry forward the measured M24 timings under their original revisions.

| Input | SHA-256 |
|---|---|
| [D19](../m24/d19.json) | `0bfa4759a3922c210f545c52385e47d74dddca0dcd73f2b8c632fec38ba6dd80` |
| [G18](../m24/compact_check.json) | `e103865a94bada5a236c7cfb8466c3e2d9ec103e5067ff671d062261b1bb916a` |

I reran the documented setup block successfully. All five synthetic tests in m24/test_beir_exact.py passed. No historical test content was opened.

## First research round

Open. Append dated entries before observing results. Include the mechanism, closest predecessor, data and split, model identities, planned comparison, time cap, and stop rule. Afterward record the command, commit, receipts, estimates, uncertainty, failures, cost, reviewer access, and decision. Keep compact artifacts under m27 and private scratch under work/m27.
