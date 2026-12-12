"""Fresh process per static artifact. Costs include tokenizer and normalization."""
import json
from pathlib import Path
import sys
import time


def run(path):
    import gc
    import resource
    import psutil
    import numpy as np
    from fastembed import TextEmbedding
    from fastembed.text import static_embedding as static
    from prepare import sha
    texts = json.load(sys.stdin)
    process = psutil.Process()
    gc.collect()
    before = process.memory_full_info()
    start = time.perf_counter()
    encoder = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(path.resolve()),local_files_only=True)
    result = next(encoder.query_embed(texts[0]))
    ready = time.perf_counter()-start
    if result.shape!=(1024,) or abs(np.linalg.norm(result)-1)>1.e-5:
        raise ValueError("query")
    for text in texts:
        next(encoder.query_embed(text))
    measure = []
    for _ in range(3):
        for text in texts:
            start = time.perf_counter_ns()
            next(encoder.query_embed(text))
            measure.append(time.perf_counter_ns()-start)
    gc.collect()
    after = process.memory_full_info()
    print(json.dumps(dict(ready_sec=ready,n=len(measure),us=np.percentile(measure,[50,95]).__truediv__(1000).tolist(),
                rss_change=after.rss-before.rss,uss_change=after.uss-before.uss,peak_rss=resource.getrusage(0).ru_maxrss,
                fastembed=sha(static.__file__))))


def main():
    import hashlib
    import platform
    import subprocess
    import numpy as np
    from compare import SEED
    from screen import TASKS,load_task
    from universal import BASE,ROOT,sha,base
    from word_repeat import digest
    dest = Path("m24/cost.json")
    if dest.exists():
        raise FileExistsError(dest)
    base()
    u19,u18,u16,u14 = [json.loads(Path(f"m24/u{i}.json").read_text()) for i in (19,18,16,14)]
    expected = {"v1":digest(BASE),"word":u14["bundles"]["word"],"union":u16["bundles"]["union"]["files"],
                "compiled":u18["models"]["compiled"],**u19["bundles"]}
    ordered = sorted(expected)
    models = {}
    for name in ordered:
        path = (BASE if name=="v1" else ROOT/"compiled_rules/compiled" if name=="compiled" else ROOT/"words"/name)
        if digest(path)!=expected[name]:
            raise ValueError(name)
        models[name] = dict(files=expected[name],bytes=sum((path/k).stat().st_size for k in expected[name]),runs=[])
    texts = []
    for task in TASKS:
        q = load_task(task)[1]
        texts.extend(q[i] for i in np.random.default_rng(SEED).permutation(len(q))[:128])
    rng = np.random.default_rng(SEED)
    payload = json.dumps([texts[i] for i in rng.permutation(len(texts))])
    first = list(rng.permutation(ordered))
    report = dict(script=sha(__file__),seed=SEED,machine=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                  os=platform.mac_ver()[0],models=models,panel=hashlib.sha256(payload.encode()).hexdigest(),
                  order=first+first[::-1],note="Two separate processes per bundle, 512 queries each, three warm passes. Median/p95 microseconds. Resident and private bytes measured after warm calls minus pre-load.")
    for name in report["order"]:
        path = BASE if name=="v1" else ROOT/"compiled_rules/compiled" if name=="compiled" else ROOT/"words"/name
        m = models[name]
        res = subprocess.run([sys.executable,__file__,str(path)],text=True,input=payload,stdout=subprocess.PIPE,check=True)
        r = json.loads(res.stdout)
        if r.pop("fastembed")!=u19["fastembed"]:
            raise ValueError("implementation mismatch")
        m["runs"].append(r)
        print(name,r["us"],r["uss_change"],flush=True)
    for name,m in models.items():
        m["us"] = np.mean([r["us"] for r in m["runs"]],axis=0).tolist()
        m["private_bytes"] = float(np.mean([r["uss_change"] for r in m["runs"]]))
    with dest.open("x") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    if len(sys.argv)>1:
        run(Path(sys.argv[1]))
    else:
        main()
