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
