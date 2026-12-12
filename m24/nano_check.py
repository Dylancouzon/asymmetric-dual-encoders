"""Mac-only routing check for FastEmbed main. Warm encoding only, no retrieval."""
import json
import time
import tempfile
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from fastembed.common.coreml import COREML_MIN_ROWS
import shared as s


def measure(model, texts):
    return np.stack(list(model.query_embed(texts, batch_size=len(texts))))


def main():
    dest = Path("m24/nano_check.json")
    if dest.exists():
        raise FileExistsError(dest)
    nano = Path.home() / ".cache/huggingface/hub/models--Qdrant--constella-nano/snapshots/6bb167dc6f60d3992602235b8e8aaa374a309168"
    texts = s.load_public("nq", with_corpus=False)["q_texts"]
    texts = [x for x in texts if len(s.enc.tokenizer.encode(x).ids) <= 64][:256]
    report = {"script": s.sha_file(__file__), "revision": nano.name, "min_rows": COREML_MIN_ROWS,
              "fastembed": "523b86d6532c02ef60631d4936533ba02c455d6f", "lengths": [64], "timings": {}}
    with tempfile.TemporaryDirectory() as temp:
        models = {name: TextEmbedding("Qdrant/constella-nano", specific_model_path=str(nano),
                                    local_files_only=True, providers=[name+"ExecutionProvider"],
                                    coreml_lengths=[64], cache_dir=temp) for name in ("CPU", "CoreML")}
        runner = models["CoreML"].model._coreml_runner
        assert runner is not None
        report["providers"] = runner.session(64).get_providers()
        for size in (1, 16):
            for model in models.values():
                for _ in range(4):
                    measure(model, texts[:size])
            times = {k: [] for k in models}
            cosines = []
            for i in range(64):
                batch = texts[(i*size)%256: (i*size)%256+size]
                vectors = {}
                for key in list(models)[::(1 if i%2 else -1)]:
                    start = time.perf_counter_ns()
                    vectors[key] = measure(models[key], batch)
                    times[key].append((time.perf_counter_ns()-start)/1e6)
                cosines.extend((s.unit(vectors["CPU"])*s.unit(vectors["CoreML"])).sum(1).tolist())
            report["timings"][size] = {"p50_ms_per_batch": {k:float(np.median(v)) for k,v in times.items()},
                                        "min_cosine": min(cosines)}
    print(report)
    dest.write_text(json.dumps(report, indent=2)+"\n")


if __name__=="__main__":
    main()
