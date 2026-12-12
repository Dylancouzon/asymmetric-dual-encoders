"""Additional background-load observations, separate from the B4 idle gate."""
import json
import sys
import time
import numpy as np
import psutil
import bench
from public_words import sha,save


def observe(folder,stage):
    probe=[psutil.cpu_times_percent(interval=1).idle for _ in range(5)]
    with (folder/"idle.jsonl").open("a") as f:
        f.write(json.dumps([time.time_ns(),stage,probe])+"\n")
    print(stage,probe,flush=True)
    if np.median(probe)<70:
        raise RuntimeError("background load too high")
    return probe


# Only change execution admission and the destination. Leave standard trials intact.
if __name__=="__main__":
    bench.idle=observe
    bench.run(sys.argv[1], diagnostic=sha(__file__))
