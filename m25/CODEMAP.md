# M25 code map

M25 used the M24 helpers and input manifests from commit `67de1de9be6bd0db94cca584bf3f2d4ffdaeba5c`. For reproduction, use a separate worktree at the [complete Nano research snapshot](https://github.com/Dylancouzon/asymmetric-dual-encoders/tree/698d75583005f82e21cdded124f30f6fd21450b2). This keeps the pinned dependencies together without bringing the Zero milestone into main.

```sh
git fetch origin m25-nano-v2
git worktree add --detach ../nano-m25-replay 698d75583005f82e21cdded124f30f6fd21450b2
cd ../nano-m25-replay
```

The synthetic selection test imports `m24/prepare.py` and loads the Nano tokenizer. Run it after the first setup step below.

Use Python 3.12 in a separate .venv. Keep all private inputs, model files, and logs in ignored work/m25. Start from [the plan](../instructions-m25.md). M24 prepare.py defines both public development tasks. Its ROOT must never target a writable M24 location.

Use a fresh ignored work/m25 directory. Install [requirements.txt](requirements.txt) into .venv. Use umask 077. Set M24_INPUT to the read-only M24 work directory containing only the approved inputs. Set HF_HUB_OFFLINE=1, OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=2, VECLIB_MAXIMUM_THREADS=2, and RAYON_NUM_THREADS=2. Use four ORT threads. Run from the repository root with Python assertions enabled.

1. Save the [current revision metadata](https://huggingface.co/api/models/Qdrant/constella-nano/revision/ef9f8585f665b5a2eff02f2db773f1a233d98348?blobs=true) as work/m25/hub.json. Cache the six [runtime files](baseline.json) under the historical revision. Run .venv/bin/python m25/nano.py parity.
2. Use the completed natural inputs described in m24/u56.json and m24/d20.json. Run m25/nano.py train with SMOKE=1, then without SMOKE. This prepares the inputs to the three fits. The exact row positions derive from the ordered token stream and seeds.
3. Run m25/development.py with the U1 squad and esci meta.json and vectors.npy files. This checks the independently reconstructed IDs, labels, M24 order, source hashes, and direct CPU scores against FastEmbed. The historical SQuAD builder hash predates the ESCI-only fix in m24/prepare-original.patch.
4. Run m25/screen.py. Keep the paired arrays private. Never combine these development scores with external results.

5. Run m25/eligible.py screen. This checks the tokenizer and parameter cap. Only eligible_for_repeat can trigger a disjoint check. No variant qualified.
6. Run m25/extra.py export, m25/extra.py run, and m25/eligible.py extra. The U4 judged and U5 paragraphs directories must match their committed metadata. The data loader removes development matches before the three fits. It chooses the highest scoring Exact product and the highest scoring judged Irrelevant product for each retained ESCI query. The shared variant keeps coefficients with the same sign. Both variants truncate the update to rank 192 before scoring. A scale can be folded into one factor.
7. Run m25/stress.py after the quality decision. Run m25/recheck.py prepare to extract grouped paired scores. Run recheck.py replay with only paired.json in a private directory. The second bootstrap uses an independent random number generator.
8. Run m25/providers.py release, then m25/providers.py main with PYTHONPATH pointing at the pinned FastEmbed main checkout in work/m25/main. Keep separate compilation caches. Combine the profile JSON files with jq -s 'map(del(.traces[]?.ops))'. Each ORT session includes its own model_run count. The main Core ML session runs once during warmup. An execution during warmup alone does not establish dispatch.
9. Set M15_INPUT to the read-only input root with the approved qdrant/qdrant binary, e16-quantization-pilot/storage, and hub_vectors/fiqa. Use a free local port pair. Run m25/serve.py smoke, then m25/serve.py timing in a confirmed window. Unset PYTHONPATH for the launcher. The script selects each worker's checkout, verifies the graph, and removes only its own disposable server copy. It never changes the source collection. The M24 historical order proof at c187558 supplies the FiQA ID and text hashes.
10. Use [the input inventory](https://github.com/Dylancouzon/asymmetric-dual-encoders/blob/67de1de9be6bd0db94cca584bf3f2d4ffdaeba5c/m24/INPUTS.md) for approved training revisions and attribution. The only training sources used in M25 were SQuAD by Rajpurkar et al. (CC BY-SA 4.0) and Amazon Science ESCI (Apache 2.0). Keep these notices and the MIT notices from Qdrant and NovaSearch for any future distribution. The private scripts require the completed M24 caches. They cannot rebuild those caches from a standalone clone.

Run m25/export_check.py for separate hidden-state parity and unprofiled Core ML reproduction. Run .venv/bin/python m25/verify.py timing to check recorded results and print timing medians. The initial screen hash is checked against Git commit bc73b34. The later generic scorer reuses the same metric and uncertainty calculation.

## Second round

Follow [ROUND2.md](ROUND2.md) after reproducing the first baseline. Use [requirements-r2.txt](requirements-r2.txt) and create private work/m25/r2/logs. Run m25/backbone.py first. Run m25/readout.py with smoke, build, and eval in order. The extractor authenticates and reuses completed shards. Use a new private directory for any independent rerun. The stored bounds use a linear span. See [the continuation log](ROUND2_LOG.md) for limitations.

Run m25/middle.py after the feature probes. Run m25/learn.py smoke, then train 25 C1 C2 C3 C4 C5 C6 C7 and score continued 25 C1 C2 C3 C4 C5 C6 C7. The train command writes private predictions keyed by arm and seed. The score command rechecks input identities, the released baseline and each prediction digest. The development rule needs three seeds even when the common scorer flags a single seed.

Run m25/gradcheck.py before the C fits. The ln control intentionally reproduces a device discrepancy. Only ln_input and full can satisfy the training preflight. Keep MPS job sizes bounded. Use a separate process per fit to release allocations.

Use m25/stage.py continued after the C pilot. Only this stage file governs fit and repeat eligibility. The older screen flag and eligible.py apply to round one only. Run additional fits in separate processes for the listed arms at seeds 26 and 27. Use learn.py score continued3 25,26,27 C4 C5 C7 then stage.py continued3 continued.

For the D pilots run m25/preferences.py 25 smoke, then omit smoke. Run m25/ranking.py D2 25 cpu smoke and repeat on mps. Run D1 through D8 individually with 25 mps and no smoke. Use learn.py score preferences 25 D1 D2 D3 D4 D5 D6 D7 D8 then stage.py preferences. The first three pilot fits used the helper from a73c77f. The next helper version adds authorization checks to the C training entry point and shared scoring. Keep full document banks and predictions private.

Run m25/roster.py continued or preferences before acting on the corresponding pilot receipt. This checks every planned arm and every prediction hash and reconciles paired means. Call roster.reconcile on the three-seed report before relying on it.

Run m25/replay.py smoke to check the unmodified export. Pass C4 to replay the fixed spelling fit and write its private ONNX package. Run m25/edits.py only after successful weight and parity checks.

Run m25/headroom.py with the two authenticated M24 query matrices. Run m25/paired.py headroom continued3 preferences middle to replay paired intervals. Run m25/gates.py with smoke, fit, then score. The scoring command skips execution when no arm passes. The gates use the A probes and never need new document vectors.

The original E4 replay failed exact weight identity. Never substitute replayed weights. E5 starts from a fresh seed with m25/retained.py, then runs m25/edits.py on that private package. For H1 through H8 use m25/repair.py grad H1 then train H1, replacing the arm name in order. Use a separate process per command. Finish with repair.py score.

Run m25/multiview.py smoke. Run I1 through I6 individually as the first argument, then score. Load m25/ranking.py before development.py adds the M24 path. This keeps the ranking module name unambiguous.

J uses m25/scaled.py. It samples from U56 after removing all 20,480 rows used by the A probes. Run smoke J1 through smoke J6 separately. The smoke uses 192 training rows, tests resumed optimization, and compares gradients on two real batch sizes. After review run mine, then fit J1 through fit J6 as separate processes. Each complete training run keeps its own checkpoint before evaluation.

Use only m25/scaled_decision.py pilot to score and decide J. Skip the legacy score subcommand and its generic single-seed flag. Run scaled_decision.py list. For each listed arm, use scaled_decision.py mine 26 once per seed, then fit ARM 26. Repeat for 27. Finally use repeat to score all three if any arm qualified.

For retained E5 profiling run m25/dispatch.py release, then main with PYTHONPATH set to work/m25/main. Use M15_INPUT and the original panel from round one. Set M25_STOP_UTC to the agreed window end as Unix seconds. Run m25/retained_cost.py smoke before the window. Run it with full only during the agreed window. It reuses the original serving worker and its graph checks.

Use m25/window.py with M25_START_UTC and M25_STOP_UTC in seconds. This calls the full timing run only after five seconds at 85% idle or better. Check the log and remaining budget. Use m25/cost_summary.py on a complete 42-run report covering both private diagnostics and both baselines. The output uses medians of three run statistics. The BGE ratio compares single-client CPU encoding only.

Run m25/pooling.py smoke, fit, and score. The first command checks groups of 32 and 64 from the authenticated bank. The fit keeps the contextual token vectors in memory only. The third command reproduces the released output before checking alternatives. K1 and K3 are deterministic. Treat K2 and K4 through K8 as single pilots.

Run m25/compare_r2.py after all 38 unique B through K clean student variants. This summary replaces the original C pilots with refits where applicable. It identifies pilot refits separately from disjoint repeats. For K2 run m25/preferences.py with 26 and 27, then m25/idf.py. Use m25/combine.py only after positive effects across the three K2 fits. Run m25/paired.py with the completed report names to verify paired arithmetic.

Run m25/export_idf.py smoke and full after the K2 refits. Copy the small verified export receipt into m25/idf_export.json before provider checks. Run m25/dispatch.py with release K2, then main K2 using the pinned source path. Run m25/edits.py K2. Both private exports must be available before the paired timing worker starts. The first C4-only timer is preserved in commit 72d0e48.

For M5 only, install safetensors 0.6.2 in ignored work/m25/r2/source_deps. Add that directory to PYTHONPATH for m25/docfreq.py. It needs the two manifest-pinned nonreserved M7 development inputs used by the existing U4 and U5 exclusion functions, plus the original approved training snapshots. Keep all document counts private. The [receipt](df.json) has only checksums and sizes.

For M, run m25/specificity.py smoke then full after the private counts and refit banks are ready. Use m25/paired.py sources for an independent check. The M6 pilot reuses the stored I5 network and the fixed training table.

For the eligible M6 repeat run m25/multiview.py I5 with 26 and then 27 after the seed 25 pilot. Run m25/m6.py and m25/paired.py m6. Preserve the original checkpoint for each seed. Run m25/frozen.py smoke then full. Use m25/dispatch.py and m25/edits.py as for K2 with M6 as the model name. Commit 7e854a9 pins the selected private artifact by digest. The original E6 results use the earlier harness at b9ed3e1. For the frozen repeat set M25_PACKAGE=M6 for m25/retained_cost.py smoke and m25/window.py. Use m25/cost_summary.py M6 after a completed window.

Run m25/disjoint.py once with M24_INPUT pointing to the original local development root. The only additional prior panel files are shop_edits/input.json, done.json, and texts.json. Keep the two new private input files in work/m25/r2/repeat. Compare the small cohort receipt with m25/repeat_cohort.json. Run m25/repeat_docs.py smoke then full with m24 on PYTHONPATH. Use a separate offline teacher environment with PyTorch 2.8.0, Transformers 4.57.6, tokenizers 0.22.2, huggingface-hub 0.36.2, NumPy 2.3.5, safetensors 0.8.0, and einops 0.8.2. Give HF_MODULES_CACHE a private directory. Resume only verified 512-row shards. Return to the Nano environment for m25/repeat.py.

For M6 timing use a detached work/m25/main-m6 at 12fa81769817ab89d6e17735c07ed7e0590a616c. Set M25_PACKAGE=M6 before repeating main dispatch with this checkout first on PYTHONPATH. Clear PYTHONPATH before starting timing. Keep M25_PACKAGE=M6 for the summary. Run m25/repeat_check.py to reproduce the paired development intervals and decision independently.

The retained package is work/m25/M6. The only new shipped values besides the fitted network are the 30,522 weights in its ONNX graph. To verify the private package without rescoring, run m25/rebuild.py with the saved work/m25/r2/I5-25.pt, bank-25.npz and authenticated U56 inputs. It recomputes the table and checks the complete exported package in temporary storage. No rerun may replace the original checkpoint or receipts.

Use m25/rounding.py for the SQuAD control precision check and m25/sensitivity.py for the edit contrasts. For m25/runtime_check.py run release first, then main with M25_PACKAGE=M6 and work/m25/main-m6 first on PYTHONPATH. The reference matrices stay private. Use the same main settings and M15_INPUT for m25/neighbor_check.py. That check uses the original 128-query timing panel and requires the completed m6_timing.json.
