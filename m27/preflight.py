"""P0. Check FastEmbed main against frozen development outputs. Read-only."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN = "6af49850e422221ecebdd6c46c83de458e6442ea"
FE = ROOT / "work/m27/fastembed-main"
SIZES = {"squad": 10570, "esci": 1024, "physics": 1039, "programmers": 876}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def git(*args):
    return subprocess.check_output(["git", "-C", str(FE), *args], text=True).strip()


def main():
    check(Path.cwd() == ROOT, "Run from the project root")
    check(git("rev-parse", "HEAD") == MAIN and not git("status", "--porcelain"), "FastEmbed pin")
    sys.path[:0] = [str(FE), str(ROOT / "m24")]
    import fastembed
    import fastzero_test as d19
    import public_eval as dev
    from compact_zero import CompactEmbedding
    from generalize import frozen
    from public_words import read, sha

    check(Path(fastembed.__file__).resolve().is_relative_to(FE), "Wrong FastEmbed import")
    record = read(Path("m24/d19.json"))
    compact = read(Path("m24/compact_check.json"))
    check(d19.sources() == record["scripts"], "D19 sources")
    check(tuple(SIZES) == tuple(dev.TASKS), "Development inventory")
    v1, full, small = d19.control(False), frozen(), CompactEmbedding()
    print("FastEmbed", MAIN, "on four M24 development tasks")
    for name, n in SIZES.items():
        task = record["tasks"][name]
        ref, inputs, control = dev.receipt(name)
        _, texts, ids, _, meta = dev.load_task(name)
        check(task["reference"] == ref and inputs == meta and task["n"] == len(texts) == n, name)
        np.testing.assert_array_equal(ids, control["qids"])
        streams = (v1.query_embed(texts, batch_size=64), (full.encode(s) for s in texts),
                   small.query_embed(texts, batch_size=64))
        expected = (task["control"], task["native"], compact["digests"][name])
        for label, stream, digest in zip(("V1", "U57", "G18"), streams, expected, strict=True):
            h = hashlib.sha256()
            count = 0
            for row in stream:
                check(row.shape == (1024,) and row.dtype == np.float32, label)
                h.update(row.tobytes())
                count += 1
            check(count == n and h.hexdigest() == digest, f"{name} {label} outputs")
        print(name, n, "matched V1, U57 and G18")
    print(json.dumps({p: sha(Path("m24") / p) for p in ("d19.json", "compact_check.json")}))


if __name__ == "__main__":
    main()
