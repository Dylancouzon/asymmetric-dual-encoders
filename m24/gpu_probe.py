"""Offline Stella smoke test. No training rows or evaluation data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


def main(device):
    os.environ.update(HF_HUB_OFFLINE="1",M7_DEVICE=device,M7_ENCODER="stella-400M-v5")
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable, no fallback")
    if device=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable, no fallback")
    sys.path.insert(0,"m7src")
    import teacher as t
    if (t.DEVICE!=device or t.TEACHER_REV!="ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20" or
        t.DOC_PREFIX or t.SPEC.post_dense!="2_Dense_1024" or not t.QUERY_PREFIX):
        raise ValueError("teacher mismatch")
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    info = dict(device=device,torch=torch.__version__,teacher=t.TEACHER_REV,script=digest(__file__),
                encoder=digest(t.__file__),prefix=t.QUERY_PREFIX)
    if device=="cuda":
        info.update(gpu=torch.cuda.get_device_name(),free_total=torch.cuda.mem_get_info())
    print(json.dumps(info),flush=True)
    texts = [f"why do stars vary in color {i}" for i in range(128)]
    texts += [("test text with repeated words "*24)+str(i) for i in range(16)]
    def encode(rows,budget):
        return t.encode(rows,prefix=t.QUERY_PREFIX,dtype=torch.float16,batch_tokens=budget,device=device)
    encode([texts[0],texts[-1]],1024)
    ref = None
    for budget in (1024,4096):
        if device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        v = encode(texts,budget)
        elapsed = time.monotonic()-start
        if v.shape!=(len(texts),1024) or not np.isfinite(v).all():
            raise ValueError("invalid output")
        np.testing.assert_allclose(np.linalg.norm(v,axis=1),1,atol=1.e-5)
        result = dict(tokens=budget,rows=len(v),seconds=elapsed,rows_per_second=len(v)/elapsed)
        if ref is not None:
            result["min_cosine"] = float((ref*v).sum(1).min())
            if result["min_cosine"]<.999:
                raise ValueError("batch inconsistency")
        ref = v
        if device=="cuda":
            result.update(free_total=torch.cuda.mem_get_info(),peak=torch.cuda.max_memory_allocated(),
                          retries=torch.cuda.memory_stats()["num_alloc_retries"])
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device",choices=["mps","cuda"])
    main(parser.parse_args().device)
