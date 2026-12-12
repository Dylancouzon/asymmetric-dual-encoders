# Constella Zero. Universal experiments

See [the report](UNIVERSAL.md), [dated methods](LOG.md), and [published model identity](constella.json). All U1 to U3 files belong to Constella Zero. Each experiment exports one static int8 table per variant. Each table stays fixed across all four development tasks. D1 and D2 compare the released table with Stella. Model weights and raw texts stay outside Git.

## Recompute the development summary

Run from the repository root. Use a new output path. The first command checks the paired hit files and reconstructs the scores and intervals. It only needs the local SQuAD validation Parquet for article groups. The second command checks that the result matches the recorded summary.

```sh
scratch=$(mktemp -d)
.venv/bin/python m24/compare.py "$scratch/comparison.json" u1 u2 u3
cmp "$scratch/comparison.json" m24/comparison.json
```

## Replay a full run

Use a separate checkout with the two M7 forum caches, local Hugging Face snapshots, and an empty work/m24 directory. Use fresh destinations for all receipts. The scripts refuse existing outputs. Use the M15.1 Mac environment with PyTorch 2.8.0 and Transformers 4.57.6 for Stella. Use the main environment with [FastEmbed 523b86d](https://github.com/qdrant/fastembed/tree/523b86d6532c02ef60631d4936533ba02c455d6f) first on PYTHONPATH for scoring. Confirm the static_embedding.py hash against the receipt.

```sh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
.venv-mac/bin/python m24/prepare.py squad esci lex_doc lex_query
.venv-mac/bin/python m24/forums.py
.venv/bin/python m24/universal.py
.venv/bin/python m24/contrast.py
.venv/bin/python m24/morph.py
.venv/bin/python m24/test_screen.py
for tag in u1 u2 u3; do
    .venv/bin/python m24/screen.py "$tag" "$scratch/${tag}_source.json" squad esci
    .venv/bin/python m24/screen.py "$tag" "$scratch/${tag}_forums.json" physics programmers
done
.venv-mac/bin/python m24/teacher_check.py encode
.venv/bin/python m24/teacher_check.py "$scratch/teacher_check.json"
.venv-mac/bin/python m24/external_data.py MLQuestions TempReasonL1
.venv/bin/python m24/external.py "$scratch/external.json"
.venv/bin/python m24/check_external.py "$scratch/check_external.json"
```

The summary, D1, and precision check read the original receipts under m24. To rebuild those dependencies end to end, use the new receipts in an isolated copy. GPU reductions can change hashes. The SQuAD preparation predates the ESCI title correction. The only source change was in the ESCI branch. [The patch](prepare-original.patch) reconstructs that earlier source from prepare.py.

Each NPZ contains query IDs or refers to a matching baseline order. The two bytes per query encode ten binary hits, most significant bit first. Scores use full matrix search, stable document ID ties, and binary nDCG@10. Each JSON links to its paired file by SHA-256. U1 to U3 export paths under work/m24 are temporary development artifacts. Keep the D2 files separate from training.

# M24 archive. Collection-specific experiments

These historical experiments fall outside the [release goal](../instructions-m24.md). All scores here are exploratory.

# Build and reproduction

## Build an experimental table locally

[build_table.py](build_table.py) needs NumPy, SciPy, tokenizers, and safetensors. It uses the pinned v1 model.safetensors and tokenizer.json from [the original release](https://huggingface.co/DylanCouzon/zero-query-encoder-v1/tree/d06c1cc2b0cbf77be922459bfffe063873e69a3b). It checks both file hashes. Use normalized or unnormalized 1,024-dimensional Stella document vectors and exactly the text used to create each vector. Check document IDs first. The builder checks shape and finite values but cannot detect a reordered matrix.

Run from the repository root. Supply aligned document texts and vectors from one collection. Use a representative sample of unlabeled queries for calibration. Use an output path that does not exist.

```python
from m24.build_table import build_table
from fastembed import TextEmbedding

build_table(
    base=zero_v1_directory,
    texts=document_texts,
    vectors=stella_document_vectors,
    calibration_queries=unlabeled_queries,
    output="work/my-collection-zero",
)
encoder = TextEmbedding(
    "Qdrant/constella-zero",
    specific_model_path="work/my-collection-zero",
    local_files_only=True,
)
query_vector = next(encoder.query_embed("how do I change a port?"))
```

Use [FastEmbed main at 523b86d](https://github.com/qdrant/fastembed/tree/523b86d6532c02ef60631d4936533ba02c455d6f) for this example. The v0.9.1 release expects an ONNX file. The output contains the int8 rows and scales, tokenizer, and build metadata. The builder uses temporary local disk for compressed-by-type token counts and streams the vectors twice. Keep these files and the table under the same permissions as the collection. Use only documents you can process this way. No deployment or distribution is part of M24.

[test_builder.py](test_builder.py) checks malformed inputs, output protection, and retrieval with the real FastEmbed class. On FiQA, it reproduced 0.40571652672939784 using a separate chunked implementation. Floating-point reduction order can change rows slightly.

## Research scripts

Use the repository root, .venv/bin/python, and the existing local caches. The scripts and receipts share file stems. Preserve the original receipts when rerunning. Use a scratch directory for outputs. For scripts with fixed destinations, use a separate copy of m24 with the Python files only.

| Script | Purpose |
|---|---|
| [diagnostic.py](diagnostic.py) | Reads saved M17 and M20 scores. Checks the six public query ID sets and the single-positive rank calculation. |
| [weight_probe.py](weight_probe.py) | Fits per-query weights using the cached teacher at evaluation time. This measures an opportunity and cannot serve traffic. |
| [shared.py](shared.py) | Loads v1, verifies M15.1 vectors and document order, and scores the four small sets. |
| [context.py](context.py), [pairs.py](pairs.py) | Fit alternatives on a deterministic sample of the stand-in training list. See the matching notes for details. |
| [lexical.py](lexical.py), [fold.py](fold.py) | Compute corpus statistics, compare the two sums and the quantized table, and run matched controls. Both accept an output filename. |
| [nq.py](nq.py) | Streams the pinned local NQ Arrow corpus and verified M15 document vectors. Computes exact scores in tiles. |
| [coverage.py](coverage.py) | Measures random partial collection coverage while searching the full index. |
| [fastembed_probe.py](fastembed_probe.py), [fast_path.py](fast_path.py) | Compare the public API with a process-local prototype. Pass stable or main and an optional output filename. |
| [nano_check.py](nano_check.py) | Checks Core ML separately on short Nano queries. |
| [check_graph.py](check_graph.py) | Starts Qdrant on loopback with a temporary copy of M15's E16 storage. Checks original-vector parity before approximate search. |

The M15.1 stand-in fit list is local and differs from the original M8 fit list. The Mac cache locations and hashes are in shared.py and the individual receipts. The experimental scripts require the project environment. Only build_table.py is independent of that environment.

For the FastEmbed tests, set PYTHONPATH to the source root of the stated revision before starting Python. The source archives used here are in ~/Documents/Codex/2026-12-11/zero-v2. Do not run two timing jobs simultaneously.

```sh
sources="$HOME/Documents/Codex/2026-12-11/zero-v2"
export RAYON_NUM_THREADS=4
PYTHONPATH="$sources/fastembed-stable" .venv/bin/python m24/fastembed_probe.py stable /tmp/m24-stable.json
export PYTHONPATH="$sources/fastembed-main"
.venv/bin/python m24/fastembed_probe.py main /tmp/m24-main.json
.venv/bin/python m24/test_builder.py
```

## Independent V2 work

[The V2 report](V2.md) supersedes the original universal screen. Keep the original receipts and run in a scratch checkout. All paths below are relative to the repository root. The scoring and comparison scripts refuse existing outputs. The Mac environment runs pinned Stella. Use the main environment and FastEmbed snapshot specified above for scoring.

| Step | Script and output |
|---|---|
| U4 | Run judgments.py in the Mac environment, then selective.py in the main environment. The output tag is u4. |
| U5 | Run paragraphs.py in the Mac environment, then listwise.py. The output tag is u5. |
| Repeats | Run replicate.py prepare in the Mac environment. Run replicate.py b and replicate.py c in the main environment. Use tags u5b and u5c. Run audit_samples.py with a new output path. |
| Learning rate | Run matched.py with each U5 tag. Append _match to its score tag. |
| Query overlap | Run overlap.py audit once. Run overlap.py with each U5 tag. Append _strict to its score tag. |
| Score | For each tag, run screen.py twice as in the preceding instructions. Use m24 as the output directory inside the scratch checkout. Run compare.py m24/TAG.json TAG for each tag. |
| Compare | Run paired.py and sensitivity.py with new JSON paths. They reconstruct the comparisons from the score receipts and compressed hits. |
| D3 | Run capacity.py with a new output path. It needs the D1 teacher caches. |
| U6 | Run directions.py, then check_directions.py. The latter checks the real word-order example and D3 projection. |
| D4 | Run blocks.py in the Mac environment and block_scores.py in the main environment. The cache contains diagnostic vectors derived from evaluation inputs. Never use it for training or publication. |

The new numerical tests are test_selective.py, test_listwise.py, and test_capacity.py. U4 and U5 tests compare analytic gradients against PyTorch autograd. The D3 test checks the nonnegative solution, signed projection, degenerate fallback, and the order feature. The main environment with the pinned FastEmbed path runs them all.

## Query architecture and native search

Run the following from the root in a scratch checkout after U4, U5, their strict repeats, and U6. Keep the pinned FastEmbed source first on PYTHONPATH. The local C++ library uses a fixed 1,024-coordinate layout and expects encoder-generated token IDs and locally compiled trees. Never load an untrusted model into this prototype. The standalone model uses the tokenizer only at inference. Its evaluation harness also loads the v1 comparator.

```sh
clang++ -O3 -std=c++17 -Wall -Wextra -dynamiclib m24/rules.cpp -o work/m24/rules.dylib
.venv/bin/python m24/rules.py
.venv/bin/python m24/rule_scores.py
.venv/bin/python m24/rule_controls.py
.venv/bin/python m24/compose.py
.venv/bin/python m24/native_search.py
```

The native search check expects the existing local M15 Qdrant binary and E16 storage. It starts an isolated server on loopback with a temporary copy. It never queries the original service. The score receipts separate exact relevance from ANN overlap and client timings. See [WSL access](WSL.md) only for optional future GPU work.

## U8 to U14 and D5

Use the same environment and U7 inputs. Run in a scratch checkout. Every scoring command expects unused output paths. The replay check below verifies all point estimates and paired intervals from stored binary hits and the baseline receipts.

```sh
.venv/bin/python m24/verify_changes.py u8 u9 u10_11 d5 u12 u13
.venv/bin/python m24/ranking.py
.venv/bin/python m24/project.py
.venv/bin/python m24/breadth.py u10_11
.venv-mac/bin/python m24/order_probe.py
.venv/bin/python m24/probe_scores.py d5
.venv/bin/python m24/studio_input.py
```

Run kernels.py and transport.py from the directory containing inputs.npz, using the input digest printed by studio_input.py. Use NumPy 2.0.2 and separate thread limits of eight and seven for the two processes. The laptop expects the numerical outputs under work/m24/studio. Use kernel_check.py for U12. The original breadth.py u12 path has a single-precision cross-check that fails before scoring. The corrected check uses double precision and a separate Cholesky solve. Use probe_scores.py u13 for U13. The optional gpu_probe.py takes mps or cuda and runs synthetic data only. For U14, run words.py in the Mac teacher environment and word_scores.py with pinned FastEmbed.

## Vocabulary scale, compact export, and retrieval latency

Use the same pinned FastEmbed path and the main environment unless indicated. See LOG.md before replay. For U14 repeats, run word_repeat.py then check_combined.py. For U15, run counterfactual.py in the teacher environment then counter_scores.py in the main one. U16 and U17 use mine_vocab.py, vocab_worker.py in the teacher environment, then vocab_scores.py with arguments u16 and u17 separately. The worker takes numeric token IDs only. Generate them from the second element of each words.json and pairs.json row. Its receipts and vectors belong in work/m24/doc_vocab. D6 uses ideal_words.py collect in the teacher environment then ideal_words.py score in the main one. Never use the D6 directory for training or deployment.

Run compile_rules.py, compact.py, cost.py, e2e.py timing, and e2e.py quality in that order. Use the same local server conditions as native_search.py. The U20 packed evaluator compiles its own intervals from the hash-checked U7 tree at startup. Only load the trusted original model. The packed file is a research artifact. No public model loader is included.

```sh
clang++ -O3 -std=c++17 -Wall -Wextra -dynamiclib m24/masks.cpp -o work/m24/masks.dylib
.venv/bin/python m24/masks.py
.venv/bin/python m24/verify_changes.py u14 u14_repeat u15 u16 u17 d6 u18 u19 compact_rule
```

## Studio inputs and U21

Run omit_input.py after U18 and U19. It writes work/m24/omit/omit.json with numeric sequences, deletion positions, and raw vector lengths. Keep compact.json on the laptop. Run omit_worker.py in the isolated offline environment with omit.json, local.json, and the matching m7src/{_paths,teacher,encoders}.py. Return omit_out.npz and omit_receipt.json to work/m24/omit. Run omit_scores.py in the laptop FastEmbed environment, then verify_changes.py u21.

The Studio uses a private working directory with its own HOME, TMPDIR, Python, Hugging Face cache, and package environment. The teacher environment pins Python 3.12.12, torch 2.8.0, transformers 4.57.6, NumPy 2.3.5, huggingface-hub 0.36.2, safetensors 0.8.0, and einops 0.8.2. Use the ten verified files from the pinned teacher snapshot, including the 1,024-dimensional dense layer. Limit to one MPS process, with lower priority and resource checks. Remove temporary numeric inputs and outputs on the Studio after checking the laptop receipts. No password, user key, or shared configuration belongs in this repository.

## Quick synthetic and receipt checks

```sh
PYTHONPATH="m24:$PYTHONPATH" .venv/bin/python -m unittest test_breadth test_capacity test_screen test_selective test_listwise
.venv/bin/python m24/verify_changes.py u8 u9 u10_11 u12 u13 d5 u14 u14_repeat u15 u16 u17 d6 u18 u19 compact_rule
```

The binary hit verifier recomputes the scores from flags using an independent discount expression. It uses the original article grouping and resampling function for the paired intervals. Use the independent NumPy traversal in check_combined.py to verify the U14 combination from the fitted files.

## D7, U22, and U23

Run gap.py with the compact_rule and teacher_check receipts to reproduce the score decomposition. Run rank_loss.py in the FastEmbed environment for U22. It uses the three strict U5 banks.

For U23 run lex_synthetic.py prepare in the same environment. In the private Studio environment, place the script beside the generated syn_job.json and vocab.npz and run lex_synthetic.py worker. Return syn_receipt.json and syn_out.npz to work/m24/syn. Use lex_scores.py locally, then verify_changes.py u22 u23. All scripts expect new output paths.

## D8 and U24

Run edge_effects.py collect with .venv-mac, then edge_effects.py score with FastEmbed. Never give the resulting diagnostic vectors to training code. The training inputs for U24 come from role_inputs.py screen stats. These are exploration-only teacher residuals and numeric token lists, under work/m24/roles. Run role_fit.py run from that directory with the laptop environment and then role_scores.py from the repository root. The sparse factors are indexed by direction, marker, and principal component. Use verify_changes.py d8 u24 to check scores.

## U25

Use sketch_inputs.py with the U24 source under work/m24/roles, then sketch.py fit and sketch.py score. The fit includes an explicit third-order tensor check. Run verify_changes.py u25. Both seeded hash maps use the same teacher targets.

## U26 and U27

Run dict_inputs.py in the FastEmbed environment after U24, then dict_worker.py job. Transfer edge_job.json, edge_keys.npz and dict_worker.py to the private Studio directory. Run dict_worker.py run in the isolated teacher environment. Bring edge_receipt.json and edge_out.npz back to work/m24/edge_dictionary. Independently run dict_reference.py in the laptop teacher environment. Run dict_scores.py and marginal.py in the FastEmbed environment. Check the paired results with verify_changes.py u26 u27. The small lookup arm uses the same denominator as the full dictionary, including edges absent from training.

Run test_interaction.py in the FastEmbed environment for synthetic checks of U24 through U27. The tests do not read training examples, evaluation cases or result receipts. Imports currently require the U7 native library.

Run missing_edges.py after U26 and D8. Its D9 outputs are diagnostics only. The training builders must never consume them.

## U28

Run orth_input.py locally. Transfer orth_rows.npz and orth_source.json under work/m24/random_queries, with dict_worker.py and orth_worker.py. Run orth_worker.py run on the isolated Studio with the pinned teacher. Return orth_out.npz and orth_receipt.json to that local input directory for orth_scores.py. Use orth_worker.py test for the synthetic projections.

## U29 local prototype

The prototype reads only the trusted experimental files at work/m24 and uses a locally built dynamic library. Build it after U16 and U20 on the Mac, with the repository as the working directory. Do not load weights or executable libraries from an untrusted source. No checkpoint or dynamic library is published. Output is one normalized vector for the existing Stella index.

```sh
.venv/bin/python m24/local_zero.py --build
.venv/bin/python m24/local_zero.py --query 'How does vector search work?'
```

Run local_check.py, local_speed.py, local_audit.py and local_process.py with the FastEmbed environment. The latter three measure the local serving configuration and fresh-process memory. The one-tokenizer implementation uses the union table, original packed U7 rules and a frozen integer expansion for those rules. Its C++ uses 128-bit integers and targets Clang on this Mac. These are prototypes outside stock FastEmbed. Keep u29_speed and u29_process separate. They differ in process layout, retained client state and timing order.

## U30

Run unseen.py and unseen_repeat.py in the FastEmbed environment after U29. The full and two half fits use the same frozen union table. The fallback applies only to eligible word groups that still split in context. The separate verification uses explicit counts, an independent raw pooling calculation and a control excluding covered spellings. Run verify_changes.py u30 u30_repeat.

## U31 packed model

Build after U30 with the commands below. These create local scratch assets and use the original v1 tokenizer. The packed native code accepts only verified local files. The four-bit setting applies to the additional word vectors. It preserves v1 and the fallback coefficients in int8. Use the FastEmbed environment for word_check.py and word_speed.py, then run verify_changes.py u31.

```sh
.venv/bin/python m24/word_native.py --build
.venv/bin/python m24/word_native.py --bits 4 --query 'How does vector search work?'
```

## U32

Keep the two U28 float32 mean arrays from the Studio until this check completes. Copy them into work/m24/random_queries, verify their digests, and run control_repeat.py. The compact and union tables share spellings under different row IDs. Some initial quantized probes differ slightly. Use both the updated-row and starting-row transfers. Run verify_changes.py u28 u32.

## U33

Run wide.py prepare and wide_penalty.py in the FastEmbed environment. Transfer only wide.py, wide_job.json, and wide_inputs.npz to the isolated Studio with dict_worker.py and the pinned teacher. Run wide.py worker there. Return wide_out.npy and wide_receipt.json to work/m24/wide. Run wide_scores.py on the laptop and verify_changes.py u33. The means from U28 set the fixed scale. The new input rows come from U16. Run wide.py check for a synthetic check of the centering.

## U34

Run vector_trees.py fit after U24. Run vector_trees.py score, then verify_changes.py u34. The check command tests a toy tree against direct splitting and a sparse leaf regression against a dense solve.

## D10 and U35

Run representative.py collect in the laptop teacher environment and representative.py score with FastEmbed. Keep these development-only probe aggregates separate from any training code. Verify with verify_changes.py d10.

Run states_input.py in the FastEmbed environment. Transfer states_worker.py, states_job.json, states_input.npz and work/m24/syn/vocab.npz as states_vocab.npz to the isolated Studio, with dict_worker.py and the pinned teacher available. Run states_worker.py. Bring states_out.npz and states_receipt.json back to work/m24/states. Run states_scores.py with FastEmbed and verify_changes.py u35. Use the 128-query alignment check before accepting any scores.

## D11

Run overlap_effect.py after D8, D10 and U32 in the FastEmbed environment. Check with verify_changes.py d11. The two combinations are diagnostics only.

## U33 repeat and U36

Run wide_repeat.py prepare locally. Transfer wide_repeat.py and the two new inputs from work/m24/wide_repeat to the Studio after archiving and removing the first run's private working files. Run wide_repeat.py worker with wide.py and dict_worker.py. Return wide_out.npy and wide_receipt.json to that repeat directory. Run wide_repeat.py score locally. Check with verify_changes.py u33_repeat.

Run anchors.py check and anchors.py prepare locally. Transfer anchors.py and anchor_job.json to the isolated Studio. Run anchors.py worker with dict_worker.py and the same pinned teacher. Return anchor_receipt.json and anchor_out.npz to work/m24/anchors. Run anchor_scores.py with FastEmbed and verify_changes.py u36.

## U37

Use the exact English Wikipedia title dump URL and hash in title_input.py, stored in work/m24/titles. Run title_input.py with FastEmbed. Run title_worker.py in the local teacher environment. Then run title_scores.py with FastEmbed and verify_changes.py u37. Keep the source attribution in the log and the receipt. The additional table contains raw piece IDs matched in order and int8 rows. Its reported byte count excludes base assets.

## U38

After both U33 fits run reliable_rows.py check and reliable_rows.py score in the FastEmbed environment. Run verify_changes.py u38. Each fit needs the original centered sums and returned teacher arrays. Keep both controls.

## U37 repeat

Run title_repeat.py after U33 repeat and U37, then verify_changes.py u37_repeat. The U37 scoring script expects at least one title match per development batch. Use the repeat module for an arbitrary batch, including no matches.

## U39

Run carriers.py check, then carriers.py prepare in the FastEmbed environment. The script saves numeric training carriers, a separate list of training indices and two local raw sums. Transfer only carriers.py, carrier_inputs.npz and carrier_job.json to the isolated Studio worker. Run carriers.py worker there and bring carrier_receipt.json and carrier_out.npy back to work/m24/carriers.

Use carrier_scores.py for the U39 comparison and verify_changes.py u39 for the hit and interval replay.

## U40

Use only trusted local assets. Run packed_rows.py --build in the FastEmbed environment after U31, U33, and U37. Then run packed_check.py and verify_changes.py u40. The native library is the CPU library from U31. This version gets the fallback length from the updated base rows. Test it with the following command.

```sh
.venv/bin/python m24/packed_rows.py --model titles --query "how do I combine multiple filters"
```

Use packed_speed.py with FastEmbed for timing. It starts and stops a disposable local copy as in U31. Use packed_speed.py verify for independent timestamp arithmetic. No writes to the original graph.

## U41

Run signal_titles.py in the FastEmbed environment after U37 repeat and U38. Verify with verify_changes.py u41. The main combination is signal_both_title. Keep the mean_title control.

## U42

Use the v1 snapshot from [constella.json](constella.json) and the title export pinned in public_words.py. BASE names a local alias. The public checkpoint has identical table and tokenizer bytes. The export must be in work/m24/titles.

1. Run public_words.py prepare with the project Python.
2. Run public_words.py probe offline with .venv-mac and the pinned Stella snapshot.
3. Run public_table.py check, then public_table.py train with the project Python.
4. Run public_scores.py with the FastEmbed checkout. Run verify_changes.py u42.

The build needs no prior M24 training run. The evaluator loads earlier controls. public_encoder.py is a Python reference implementation. Its file and memory costs differ from the packed prototype.

## U43

Run quad.py check and prepare after U42 training. Copy quad.py, wide.py, public_words.py, dict_worker.py, quad_inputs.npz and quad_job.json to the isolated teacher environment with the pinned m7src modules. Run quad.py worker there. Return quad_receipt.json and both quad_out arrays to work/m24/quad. Run quad_table.py in the project environment. Use quad_scores.py in the FastEmbed environment after U42 scoring. Verify with verify_changes.py u43. Checkpoint recovery requires the same job and recorded hashes.

## U44

Run synthetic_rules.py check. Run synthetic.py generate with the project Python and synthetic.py probe with the offline Mac teacher environment after U42. Run synthetic_rules.py train locally. Run synthetic_scores.py in the FastEmbed environment and verify_changes.py u44. The fresh dynamic library comes from rules.cpp. Its ABI specifies 1,024 coordinates, four trees per coordinate, and 512 nodes per tree.

For U42 without U7 artifacts run public_eval.py replay in the FastEmbed environment. Scoring needs U1 frozen inputs and v1 receipts. The final parity check uses committed U42 results. In the original U42 and U44 receipts, training at the top level names the U7 control inputs only. U42_replay and U43 omit this control. For U43 use public_eval.py u43 in place of verify_changes.py.

## D12

Run pair_limits.py in the FastEmbed environment and verify_changes.py d12. It needs the diagnostic D8 and D10 sums and the U41 and U42 builds. It cannot export a model.

## U45

Run anchor_pairs.py check and prepare after U42. Run anchor_pairs.py probe in the offline Mac environment. Use pair_factor.py check and train locally. Run pair_scores.py then public_eval.py u45 with FastEmbed. The full control needs 64 private teacher effect shards. The compressed branch uses factor.npz and U42 only at inference. Factor dimensions and orientation are in pair_factor.py.

## U46

Run deletion.py prepare locally with U43 available. Send deletion.py, del_inputs.npz and del_job.json to the same isolated offline U43 environment. Run deletion.py worker. Return del_receipt.json, del_out0.npy and del_out1.npy to work/m24/deletion. Use deletion_fit.py locally before deletion_scores.py with FastEmbed. The evaluator checks all contrasts and the parent's packed hits. The remote del_cache files use the quad checkpoint helper.

## D13

Run split_diagnostic.py with FastEmbed and the committed hit receipts. No new teacher evaluation. Values are contributions to the original equal-task mean.

## U47

After synthetic.py generate and U43, run geometry_input.py prepare locally, then geometry_input.py probe in the offline Mac teacher environment. Run geometry_fit.py check and train, then geometry_scores.py with FastEmbed. The probe shards use quad.py's checkpoint helper. geometry_scores.py computes word-local features from full-precision rows as a reference.

## D14

Diagnostic only. missing_limits.py collect in the offline Mac environment creates private query outputs from development terms. Run missing_limits.py score with FastEmbed. No file from this experiment may be used by a build.

## U48

Run forms.py prepare locally, forms.py probe in the offline Mac teacher environment, and forms_fit.py train locally. Use forms_scores.py with FastEmbed for independent spot checks and paired hit verification. The seed dump is identical to U42. No queries enter vocabulary construction.

## U49

After U48 run native_build.py check and build with the project Python. The builder invokes clang++ and writes native_public.cpp's library and trusted local bundles to work/m24/native_public. The wrapper uses the original tokenizer and has no U7 runtime dependency. Use only with local files from this build.

```sh
.venv/bin/python m24/native_public.py --model broad2 --query "why is the sky blue"
```

Use the FastEmbed environment for native_quality.py and native_timing.py, then native_timing.py verify. The latter timing script owns a temporary copy of the same U40 graph. It checks every timing against the stored raw arrays and includes the hash of the local binary. The request panel and parameter configuration match U40. The standalone serving path here is a prototype. No upstream FastEmbed change was made.

## U50

Run legacy_transfer.py in the FastEmbed environment after U41 and U48. Verify with verify_changes.py u50. This branch consumes historical training artifacts. Never import it into a public build.

## U51 and U52

Run forms_groups.py prepare locally after U48. On the offline U43 worker, use an empty run directory for quad inputs and outputs. Copy forms_groups.py and its quad_inputs.npz and quad_job.json, then run forms_groups.py worker and extract. The wrapper binds the U51 seeds, number of passes and script hashes in this process only. Copy quad_receipt.json, forms_receipt.json, and both forms_out arrays back to work/m24/forms_groups. Run forms_context.py locally. Use extended_scores.py u51 with FastEmbed.

Run tail_forms.py prepare, probe, and train on the laptop. Use the offline Mac teacher for probe and the project interpreter for the other two. The wrapper reuses the U48 probe and quantization code with a separate output directory and validated inputs. Run extended_scores.py u52 in the FastEmbed environment. Check both trim hit arrays for equality. Both runs exclude derivatives from the trimmed parent.

## U53

Use the FastEmbed environment for legacy_native.py --build, legacy_quality.py, legacy_trace.py, legacy_timing.py, and legacy_timing.py verify. Run verify_changes.py u53. The CPU prototype reuses word_native.cpp and masks.cpp. The timing launcher is native_timing.py. The initial segmentation count in u53.json reapplied U16 to both tokenizers. Use u53_trace.json to count differences from U50. Use only trusted locally built files. Both variants inherit the historical training caveats.

```sh
.venv/bin/python m24/legacy_native.py legacy8 "why is the sky blue"
```

## U54 and U55

Use natural_input.py prepare in the FastEmbed environment. The preparation needs the pinned local SQuAD and ESCI sources. Use natural_input.py probe in the offline Mac teacher environment. The training question IDs and vectors stay local. Use the original rules.cpp compiler command in the U7 instructions. Run natural_fit.py, natural_scores.py, natural_support.py train, natural_support.py score and public_eval.py u54 u55 with FastEmbed. The controls reproduce the trim flags in u52.npz. The U55 refit also needs the U43 worker outputs and raw corrections. These separate branches use fresh screened training text. Do not feed these artifacts into title-only builds.

## D15

Run pair_budget.py collect locally in the offline Mac teacher environment after U54 and D8. Run pair_budget.py score with FastEmbed. Never use this diagnostic artifact in a model. It contains per-query sums from Stella calls on evaluation terms.

## D16, D17 and U56

In the FastEmbed environment run operator_bound.py, then operator_teacher.py for D16. They use already scored top-ten flags. Run active_basis.py for D17. Only the Active helper in that module reads model data alone. Keep its evaluation path and outputs out of training.

After U54, run term_features.py, term_fit.py, term_scores.py, and public_eval.py u56 in the FastEmbed environment. Set VECLIB_MAXIMUM_THREADS=1 and OMP_NUM_THREADS=4. The export uses scikit-learn 1.9.0's histogram tree fields. Use only the exported numeric threshold arrays for evaluation. The reference keeps the U42 and U48 isolated probes and term statistics local.

## U57 and D18

Build U49 and U56 first. Run term_build.py and term_quality.py with the U56 environment, then public_eval.py u57. After local jobs stop use the original FastEmbed environment for term_timing.py and term_timing.py verify. Run term_precision.py in the U56 environment to compare independently unpacked features and outputs. Use a fresh output directory to rebuild. The loader requires trusted local assets in work/m24/term_native. Use the build receipt to identify model bytes. The shared library depends on the compiler and platform.

```sh
.venv/bin/python m24/term_native.py --model terms2 --query "why is the sky blue"
```

The wrapper uses NumPy and tokenizers. It shares the structure layout in native_public.py. The C++ code includes native_public.cpp. No Stella teacher, training data, or server changes are required for encoding. Pass the resulting single normalized 1,024-dimensional vector to the original dense search.

### U58

Run `cross_terms.py train` with the U56 environment and inputs, then `cross_terms.py score` in the scoring environment. The training stage checks the U54 inputs and U56 features. It predicts each half with the other half's trees. The scoring stage compares with the native terms2 package and verifies its hit flags. Use `public_eval.py u58` to replay the saved contrasts.

### T1

[Transfer registration](TRANSFER.md) governs the complete comparison. Run `.venv/bin/python m24/transfer_check.py` for synthetic tests. Use `.venv/bin/python m24/transfer.py verify` to replay the paired scores and intervals without opening source data. The latter requires the saved T1 receipts.

To reproduce separately, use the original pinned translation and an empty destination. Use the same FastEmbed and MPS environments described above. Run `transfer_data.py prepare` once to check the nine blobs and export ordered documents. It prints each job hash. Run `transfer_docs.py TASK HASH MACHINE smoke` and then `transfer_docs.py TASK HASH MACHINE run` for each task. Use the MPS interpreter. MACHINE is local or studio. The Studio only needs the Govt document job, the pinned teacher and its three modules, transfer_docs.py and transfer_pins.json. Verify output hashes before moving its matrix and metadata back. The scoring command is `transfer.py run` in the U57 scoring environment. It requires the checked U54 question inventory, four development sources for overlap, and both encoders. Only the replay command is needed for existing receipts.

### D19

Use the U57 environment with FastEmbed main at 523b86d first on PYTHONPATH. The one-time `fastzero_pack.py` conversion reads trusted U57 files into work/m24/fastzero. Run `fastzero_test.py` in a separate checkout without an existing D19 receipt to verify parity. The local adapter uses FastEmbed's query interface and safetensors reader. It pins the library in work/m24/term_native separately from the weights. The trusted Mac build and the local files must exist. Do not distribute this internal runtime.

```python
# With m24 and the pinned FastEmbed checkout on PYTHONPATH, from the repository root.
from fastzero import LocalTextEmbedding

encoder = LocalTextEmbedding()
query = next(encoder.query_embed("how does a heat pump work?"))
assert query.shape == (1024,)
```

The adapter rejects generic and passage embedding. Keep the original Stella encoder for documents. The registry belongs only to LocalTextEmbedding. The stock FastEmbed package cannot load this model on its own.

### T2

[Enterprise stress test](ENTERPRISE.md) uses separate inputs and receipts. Run `.venv/bin/python m24/enterprise.py check` for synthetic fixtures. Use `.venv/bin/python m24/enterprise.py verify` for saved score replay.

For a separate reproduction use the two verified Parquet files under work/m24/enterprise on the laptop. Keep only the document file on the worker. Generate vectors.npy locally with `enterprise.py query` in the U57 scoring environment. Use `enterprise_index.py smoke`, then `enterprise_index.py run` on the Studio with the T1 offline environment and PyArrow. Verify the input hashes and copy the query matrix to the worker. Run `enterprise_index.py rank DIGEST` with the query matrix hash. Verify the returned hashes for index.json, ranking.json and top.npy. Run `enterprise.py finish` locally to reproduce vectors, verify alignment, score and replay.

### Enterprise ID sensitivity

Strict T2 failed at input validation. See [the separate exploratory treatment](BOUNDS.md). Run `.venv/bin/python m24/enterprise_bounds.py check` and use `verify` for saved results. For a separate reproduction use the T2 sequence with enterprise_bounds.py for query generation and scoring. Use worker modes bounds-smoke, bounds-run and bounds-rank. Keep all rows. Never reuse the diagnostic as a strict T2 result.

### D20

Run `lineage.py` with the pinned export, U42, U48, U54 and U57 assets in a separate checkout without a D20 receipt. It recreates the vocabulary and token inventory under a temporary directory. The [source notes](INPUTS.md) identify inputs, required notices and unresolved release checks.

### D21

`hit_accounting.py t1` reads the saved hit grades and term counts only. The separate `t2_bounds` mode uses the enterprise sensitivity results. For that mode, recover the term limit flags by verifying vector parity on the same queries. No new search. Use separate destinations for reproductions.

### D19 timings

Run `fastzero_timing.py verify` in the FastEmbed environment to replay the saved timings. A separate reproduction uses the U57 local Qdrant binary and graph. Leave its GPU and CPU otherwise idle. Each fresh process measures memory after a full warm pass and a second timed pass. The time to first vector starts after Python imports. The comparison includes asset verification for the prototype. The live test uses the U57 launcher with a disposable graph copy, localhost gRPC, and the original seeds.

### D22

Use `deployment_limits.py verify` in the FastEmbed environment. Regeneration in a separate checkout needs the U54 token inventory and D19 assets. The panel uses nine nested prefix lengths per sample. Memory changes start after reconstructing the entire input panel in each process. The two memory experiments have different baselines.

### D23

Use `tiled.py verify` to replay the separate scratch implementation timing. To reproduce on Apple Silicon, use a separate checkout with D22 receipts. Run `tiled.py` in the same FastEmbed environment. It inserts tiled_dots.h into a temporary translation unit. The scratch binary is discarded after parity and deployment checks. D23 does not modify the pinned U57 files or release loader.

### D24

Run `m24/fidelity.py verify` in the same FastEmbed environment as D19. To reproduce on a separate checkout, use D19's prerequisites and run without arguments. Each key in the paired arrays concatenates the setting and request limit. Arrays contain v1 then U57. Exact search requests 101 IDs to detect ties at ranks ten and 100. Keep neighbor overlap separate from label-based exact nDCG.

### D25

The private preview uses the existing Python environment and FastEmbed checkout on this Mac. It runs from any working directory using the absolute path to its command. From the repository root, try the following.

```sh
work/m24/zero-preview/query "how does a heat pump work?"
```

It emits one JSON array of 1,024 numbers per argument. For repeated requests use the [D19 Python interface](#d19) to keep the encoder warm. Check the preview with `m24/preview.py verify` in the D19 environment. To build it once on a separate checkout, use the same script without arguments after D19. The command refers to absolute paths for Python and FastEmbed. It assumes trusted code and dependencies. Keep the preview private.

### D26

Use `refit.py` in a separate checkout with the U56 thread limits and environment, cached training inputs, lexical parents, original metadata and pinned FastEmbed. It refuses an existing d26.json. The temporary directory contains the new arrays. After checking metadata equality apart from elapsed time, the script links the original metadata for downstream hash checks. The repeat times in [d26.json](d26.json) allow reconstruction of the new metadata hashes from u56.json, u57.json and d19.json.

### D27

Use `public_eval.py d27` and `sum_gap.py check` in the U56 environment to replay paired statistics and verify both parents. To regenerate on a separate checkout use `sum_gap.py` without arguments. It needs the development query teacher vectors. Keep its outputs out of model fitting.

### D28

In the U56 environment use `coupled.py check` for two dense controls and `coupled.py verify` to replay the training error summaries. Run without arguments to regenerate the diagnostic separately. Each array uses the named training half and records its errors on the opposite half. Rows correspond to 32,768 SQuAD and 32,768 shopping questions in that order. Columns contain the original predictions, the independent refit and the joint refit. The final axis separates squared vector error from the sum of squared coefficient errors.

### D29

Run `coupled_rank.py check` in the U56 environment for paired score replay and 12 parent checks. To reproduce in a fresh destination, first verify D28. Use `coupled_rank.py` without arguments. It recomputes all offsets, verifies the four D28 hashes and scores their effect in memory on development. It exports no model.

### G7 to G19

Use the M5 environment and FastEmbed main at 0873d9c029ba57d761dd18eaa768d20151a2260e. Put that checkout first on PYTHONPATH. From the root, replay the recorded comparisons with the existing development inputs and U57 parents.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=4
for script in long_input repair_input challenge leaf_rank shop_edits prefix_fit long_scores wide_cost query_geometry sign_rows shared_row compact_check compact_panels
do
  .venv/bin/python "m24/$script.py" verify || exit 1
done
```

For regeneration, use a separate private checkout. Keep original receipts in the source checkout. Move each generated output aside in the regeneration checkout before its step, including compact_build.json before building. Use the scripts in that order without arguments except as follows. Keep the U57, D19, and S4 prerequisites. Check [the methods and caps](ROUND2.md) before execution.

* For G11 run shop_edits.py with prepare, embed, then score. Use .venv-mac/bin/python for embed.
* Before G13 run long_docs.py prepare, then use .venv-mac/bin/python with long_docs.py worker and a UTC deadline in YYYYMMDDHHMMSS format.
* For G14 run wide_cost.py check then timing. Before G18 run compact_zero.py build, then compact_check.py check and timing. Run timing separately on a quiet host. Enforce the 90-second deadline on the process group. Keep the D19 disposable graph and client settings.
* G18 needs trusted, immutable local assets and the private FastEmbed adapter on Apple silicon. Keep a single package per process. Use .venv/bin/python m24/compact_zero.py query 'example question' for a single vector. G19 uses this adapter on the three previous development panels.

### G20

Run .venv/bin/python m24/compact_noise.py verify in the G18 environment for the grouped contrasts and control flags. To regenerate, use a separate checkout with G9 and G18 prerequisites. Move compact_noise.json and compact_noise.npz aside there, then run without arguments. Enforce a five-minute timeout.

### B3 to B5

Use the G18 FastEmbed main environment. Keep the original B3 private files under work/m24/b3. The B3 executor and B5 both check the original December 13 deadline. Do not extend access to rerun a result. All known-suite comparisons use fresh public inputs. Keep the private scores and logs out of Git.

* B3 uses four BLAS threads. Run b3_index.py for the B1 manifest and shard checks. Run b3_report.py test for sampling and aggregation. The B3 known launch loop calls b3_run.run("known", name, objects, inputs) for every b3_index.NAMES item except arguana. Create objects with b3_run.models() once. Set inputs to b3_run.sources("known"). Use b3_arguana.py for the separate amendment. Check the private paired files with b3_report.py known verify.
* Use the same PyTorch and Transformers as B1 with .venv-mac for b3_embed.py validate then encode. Run b3_run.py external in the G18 environment. Run b3_report.py external verify and b3_sensitivity.py verify after creating the respective receipts. Omit verify only on the first summary. The original scores and access records are required for replay.
* B4 uses one BLAS thread and four OpenMP threads. Run b4_cost.py start, timings, then verify in a quiet window. Keep every trial. The JSON and aggregate arrays include no text.
* Run b5_stress.py under a 1,800-second timeout after B3 external. Use b5_stress.py verify with the original private receipts. The shared row comparison uses U57. The input damage test compares V1 and compact G18 on identical strings.
* B3 external uses the private ignored b3_external_scores.json intermediate for B5. Run b3_panels.py to create the shareable b3_panels.json and b3_panels.py verify to replay it. Never stage the intermediate. Its hash binds the redacted summary and B5.
