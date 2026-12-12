# M25 code map

Use Python 3.12 in a separate .venv. Keep all private inputs, model files, and logs in ignored work/m25. Start from [the plan](../instructions-m25.md). M24 prepare.py defines both public development tasks. Its ROOT must never target a writable M24 location.

Use a fresh ignored work/m25 directory. Install [requirements.txt](requirements.txt) into .venv. Use umask 077. Set M24_INPUT to the read-only M24 work directory containing only the approved inputs. Set HF_HUB_OFFLINE=1, OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=2, VECLIB_MAXIMUM_THREADS=2, and RAYON_NUM_THREADS=2. Use four ORT threads. Run from the repository root with Python assertions enabled.

1. Save the [current revision metadata](https://huggingface.co/api/models/Qdrant/constella-nano/revision/ef9f8585f665b5a2eff02f2db773f1a233d98348?blobs=true) as work/m25/hub.json. Cache the six [runtime files](baseline.json) under the historical revision. Run .venv/bin/python m25/nano.py parity.
2. Use the completed natural inputs described in m24/u56.json and m24/d20.json. Run m25/nano.py train with SMOKE=1, then without SMOKE. This prepares the inputs to the three fits. The exact row positions derive from the ordered token stream and seeds.
3. Run m25/development.py with the U1 squad and esci meta.json and vectors.npy files. This checks the independently reconstructed IDs, labels, M24 order, source hashes, and direct CPU scores against FastEmbed. The historical SQuAD builder hash predates the ESCI-only fix in m24/prepare-original.patch.
4. Run m25/screen.py. Keep the paired arrays private. Never combine these development scores with external results.
