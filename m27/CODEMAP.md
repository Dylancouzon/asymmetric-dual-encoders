# M27 execution map

## Check the starting point

Use branch `m27-zero-architecture` and the project root. Check `git status --short --branch` and `git worktree list` before editing. Preserve unrelated changes, including paper files. Leave Nano's branches and worktrees alone. Use the existing Mac environments if available. The handoff ran Python 3.12.13 on Apple silicon.

The handoff checkout is a private copy of [FastEmbed main](https://github.com/qdrant/fastembed/tree/6af49850e422221ecebdd6c46c83de458e6442ea) under ignored work/m27. P0 checks the revision, clean source tree, loaded package, D19 hashes, development inputs, and original float32 outputs. It needs the original trusted local assets. A Git clone alone does not include those files.

If the pinned FastEmbed checkout is absent, restore it without changing the M24 environment.

```sh
set -e
umask 077
mkdir -p work/m27
fe=work/m27/fastembed-main
rev=6af49850e422221ecebdd6c46c83de458e6442ea
if [ ! -e "$fe" ]; then
    git init -q "$fe"
    git -C "$fe" fetch --depth=1 https://github.com/qdrant/fastembed.git "$rev"
    git -C "$fe" checkout -q --detach FETCH_HEAD
fi
test "$(git -C "$fe" rev-parse HEAD)" = "$rev"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=4
.venv/bin/python -B -c 'import subprocess,sys;subprocess.run([sys.executable,"-Bu","m27/preflight.py"],timeout=120,check=True)'
```

The expected result is four matches for each of V1, full U57, and compact G18. Compare the two receipt hashes with [P0](LOG.md). Treat missing inputs or a failed hash as a setup problem. Keep working on independent ideas while resolving it. Never replace missing development files with historical evaluation caches.

For new work, check `git ls-remote https://github.com/qdrant/fastembed.git refs/heads/main`. Pin the latest main in a separate directory if it changed. Put that directory first on PYTHONPATH. Recheck the released comparator, adapter outputs, and any timing claims. Leave historical source hashes and measurements untouched. P0 intentionally checks the handoff pin.

## Reuse only what is needed

| Purpose | Starting point |
|---|---|
| Exact V1 identity and tokenizer | [Published identity](../m24/constella.json), [verified local files](../m24/public_words.py), [control loader](../m24/fastzero_test.py). Use the query API. |
| Four exposed development tasks | [screen.load_task and exact](../m24/screen.py), [source inputs](../m24/prepare.py), [forum inputs](../m24/forums.py). The private development files are work/dev/cqadup-physics.json and work/dev/cqadup-programmers.json. The four vector caches are work/m24/{squad,esci,physics,programmers}. |
| Paired comparisons | [public_eval.py](../m24/public_eval.py) and [compare.py](../m24/compare.py). Reuse the query ordering, exact flags, and SQuAD article grouping. Give each task equal weight. Some helpers write directly under m24. Route all new outputs to m27 or work/m27. |
| M24 controls | [generalize.frozen and variant](../m24/generalize.py), [full adapter](../m24/fastzero.py), [compact reader](../m24/compact_zero.py). The local packages are work/m24/fastzero and work/m24/compact_zero. Use trusted binaries only. The private library is Mac-specific. |
| Training and teacher | [Input provenance](../m24/INPUTS.md), [screening](../m24/natural_input.py), [teacher pins](../m24/transfer_pins.json), [document implementation](../m24/beir_docs.py). Use .venv-mac for pinned MPS encoding. Verify revision, length, pooling, normalization, order and dtype before reuse. Preserve the original frozen index. |
| Numerical tests | [Exact ranking](../m24/beir_exact.py), [synthetic fixtures](../m24/test_beir_exact.py), [independent checks](../m24/b3_verify.py). Reuse numerical principles. B3 assumes three models and specific dtypes. Avoid calling its dataset executor. |
| Deployment | [Timing protocol](../m24/B4.md), [native request loop](../m24/fastzero_timing.py), [process isolation](../m24/native_timing.py), [memory probes](../m24/b4_cost.py). Use new file destinations and disposable local collections. Keep historical receipts immutable. |

Use explicit paths. If working from a separate checkout, reference only the required verified development assets from the original workspace. Keep new writes isolated. Never link all of work/ or results/. Avoid the old Studio and WSL setup instructions. Local work needs no remote account. Do not store credentials, host login details, or connection commands in the handoff.

## Recordkeeping

Use one dated entry in [LOG.md](LOG.md) per decision. Keep [STATUS.md](STATUS.md) short. Record methods before observations, then add result digests and review outcomes. Put bounded experiment scripts and aggregate receipts in m27. Keep private inputs and checkpoints under work/m27. Commit and push coherent batches to the M27 branch. Inspect staged paths before committing.

## December 12 experiments

All paths below start at the repository root. The [launcher](run) pins the private FastEmbed import path and applies an outer timeout. The initial runs used its identical private copy at work/m27/run. No Studio account is necessary. Use the original .venv and the trusted local assets described above. Every package requires the local Mac CPU architecture, Python dependencies, and M24 inputs. The adapter has no network dependency.

To try the smallest no-added-word model, use the private files already built under work/m27/packed. This call prints the output shape and norm.

```sh
sh m27/run 15 -c 'from packed import Query; import numpy as np; q=next(Query("lean").query_embed("find an invoice from 2019")); print(q.shape, np.linalg.norm(q))'
```

Keep the tokenizer, encoder.dylib, manifest.json and named binary together. The adapter loads just one weight file per process. The file called joint.bin adds the character correction and four bilinear features. The file called lean.bin uses four-bit lexical and fallback rows and additive code correction. Neither loads dedicated words. Source and training inputs still require provenance and rights checks before distribution.

### Replay and reproduction

Use a clean experiment destination when rebuilding. Preserve pre-existing receipts. The measured runs deliberately stop on existing output paths. Do not delete historical records. Scripts with relative imports require the launcher. Only run the requested screen. No command below requires a closed evaluation.

| Measurement | Sources and replay |
|---|---|
| R1 | Run pieces.py full then dev.py r1. Use sh m27/run 300 m27/pieces.py full. Both steps depend on the U54 and U42 hashes. |
| R2 through R5 | Run context.py, competition.py and energy.py. The [attribution replay](competition_check.json) compares six relevance streams. |
| R6 | Run characters.py. The ordered and histogram estimates use the U54 prompted questions. |
| R7 and R8 | Run competition.py then linear.py. The latter compiles linear.cpp into private temporary storage with the original M24 lexical implementation. |
| Independent probes | See [roles](order_new.md), [self reconstruction](order_self.md), [anchors](target_new.md), [alternatives](novel_target.md), [morphology](morph_new.md), and [shuffled groups](morph_quad.md). |
| R9 | Run prepare9.py. Use the worker commands below, then score9.py. Reuse the fixed compute budget and digest checks. |
| Code families | Run codes.py, codes_repeat.py, codes_export.py and codes_add.py. Export compares the weight digests against codes.json. |
| R10 | Run build10.py and check10.py. Rebuild only in a clean private package directory. Run replay.py after all 15 screens have finished. |
| Robustness | See [agency snapshots](additional.md), [paired edits](stress.md) and [losses](losses.md). The two stress commands use the argument lists add plus lite codes and lean joint. |
| Serving | See [startup, memory, and Qdrant loopback](bench.md). Keep ambient receipts separate from idle trials. |

The R9 worker used a copy of the exact solver from characters.py. The independent fits ran concurrently. The following sequential equivalents require less memory. The worker verifies completed receipts on resume.

```sh
set -e
umask 077
sh m27/run 120 m27/prepare9.py
.venv/bin/python -c 'import pathlib; s=pathlib.Path("m27/characters.py").read_text();pathlib.Path("work/m27/r9/solver.py").write_text("import numpy as np\n"+s[s.index("def solve("):s.index("def experiment(")])'
cp m27/fit9.py work/m27/r9/fit9.py
(
    cd work/m27/r9
    export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
    ../../../.venv/bin/python -Bu fit9.py full smoke
    ../../../.venv/bin/python -Bu fit9.py full smoke
    for arm in byte even odd full sorted; do
        ../../../.venv/bin/python -Bu fit9.py "$arm"
    done
)
sh m27/run 300 m27/score9.py
```
