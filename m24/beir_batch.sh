#!/bin/bash
# Run in the private Studio project only, one bounded document batch at a time.
set -eu
umask 077
export HOME="$PWD" TMPDIR="$PWD/tmp/" XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.hf"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 PYTHONNOUSERSITE=1
export VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python_worker() { nice -n 12 .teacher/bin/python -Bu "$@"; }
for name in "$@"; do
    if [[ -e work/m24/b1/pause ]]; then echo "Pause requested before $name"; exit 0; fi
    echo "Starting $name at $(date -u)"
    python_worker m24/beir_docs.py download "$name" --root work/m24/b1
    python_worker m24/beir_order.py "$name"
    python_worker m24/beir_docs.py encode "$name" --root work/m24/b1
done
echo "Batch complete at $(date -u)"
