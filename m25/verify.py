"""Audit receipts, recompute decisions and print compact M5 timing summaries."""
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

R = Path("m25")


def read(name):
    return json.loads((R/f"{name}.json").read_bytes())


def sha(p):
    return hashlib.sha256((R/p).read_bytes()).hexdigest()


def check():
    assert sha("nano.py")==read("baseline")["source"]
    first = subprocess.check_output(["git","show","bc73b34:m25/screen.py"])
    assert hashlib.sha256(first).hexdigest()==read("screen")["source"]
    assert sha("screen.py")==read("extra")["source"]
    assert sha("extra.py")==read("extra")["inputs"]["source"]
    all_arms = {}
    for stage in ("screen","extra"):
        r,gate = read(stage),read(stage+"_eligibility")
        assert gate["source"]==sha("eligible.py") and gate["input"]==sha(stage+".json")
        for key in ("squad","esci"):
            b = r["tasks"][key]["baseline"]
            assert b["source"]==sha("development.py") and b["baseline"]==sha("baseline.json")
            assert b["ndcg"]==b["reference"]["ndcg"]
            for name,rows in r["tasks"][key]["variants"].items():
                vals = [v["ndcg"]-b["ndcg"] for v in rows.values()]
                assert abs(statistics.mean(vals)-r["arms"][name][key][0])<1e-12
        for name,arm in r["arms"].items():
            assert name not in all_arms
            average = (arm["squad"][0]+arm["esci"][0])/2
            assert abs(average-arm["macro"][0])<1e-12
            assert average<.003 and not gate["arms"][name]["eligible_for_repeat"]
            all_arms[name]=average
    assert len(all_arms)==16 and max(all_arms,key=all_arms.get)=="ends0"
    s = read("stress")
    assert s["script"]==sha("stress.py")
    for k,v in [("nano_loss","nano_vs_clean"),("layer4_change","layer4_vs_nano")]:
        assert abs(s["macro"]["typo"][v][0]-read("recheck")[k][0])<1e-12
    profiles = read("profiles")
    assert len(profiles)==20
    for p in profiles:
        assert sha("providers.py")==p["source"]
        failed = p["fastembed"]=="0.9.1" and p["batch"]==16 and p["requested"].startswith("CoreML")
        assert failed!=p["passed"]
    print("Verified 16 development stops, stress replay and 20 provider checks")


def timing():
    report = read("timing")
    assert sha("serve.py")==report["source"]
    rows = report["runs"]
    assert len(rows)==30 and len({r["panel"] for r in rows})==1
    buckets = {}
    for row in rows:
        assert row["n"]==128 and row["incremental_peak"]==row["peak"]-row["process_baseline"]
        assert abs(row["cold_first_vector_ms"]-row["load_ms"]-row["first_ms"])<1e-5
        key = row["revision"][:7],row["model"],row["provider"].split("Execution")[0]
        buckets.setdefault(key,[]).append(row)
    assert len(buckets)==10
    for key,runs in sorted(buckets.items()):
        assert sorted(r["repeat"] for r in runs)==[0,1,2]
        def median(*keys):
            def get(r):
                for k in keys:
                    r = r[k]
                return r
            return round(statistics.median(map(get,runs)),4)
        def pct(*keys):
            return [median(*keys,i) for i in (0,1)]
        def mib(k):
            return round(median(k)/2**20,1)
        info = [median("load_ms"),median("cold_first_vector_ms"),mib("process_baseline"),mib("added"),
                mib("total_rss"),mib("peak"),mib("incremental_peak"),pct("token_ms")]
        if "batch16_ms" in runs[0]:
            info.append(pct("batch16_ms"))
        if key[1]=="bge":
            info.append(pct("encode_ms"))
        else:
            for n in ("1","4"):
                info.extend([pct(n,"encode_ms"),pct(n,"total_ms"),median(n,"qps")])
            info.append(median("ann_overlap"))
        print(*key,*info)


if __name__=="__main__":
    check()
    if "timing" in sys.argv:
        timing()
