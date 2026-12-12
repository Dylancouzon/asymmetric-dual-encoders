"""Enforce tokenizer identity and parameter limits before any advancement."""
from tokenizers import Tokenizer
import hashlib
from nano import BASE,HUB,ROOT,read,sha,save,model,package


def verify():
    assert read(ROOT/"baseline.json")["files"]==package()
    job = read("m24/u56.json")["training"]["job"]
    v1 = HUB/"models--DylanCouzon--zero-query-encoder-v1/snapshots/d06c1cc2b0cbf77be922459bfffe063873e69a3b/tokenizer.json"
    assert sha(v1)==job["v1"]["tokenizer.json"]
    m = model()
    ts = [Tokenizer.from_file(str(p)) for p in [v1,BASE/"tokenizer.json"]]+[m.model.tokenizer]
    assert ts[-1].truncation["max_length"]==512
    for tok in ts:
        tok.no_padding()
        tok.no_truncation()
    assert ts[0].to_str()==ts[1].to_str()==ts[2].to_str()
    return dict(source=sha(v1),pipeline=hashlib.sha256(ts[0].to_str().encode()).hexdigest(),
                runtime=sha(ROOT/"baseline.json"))


def gate(report):
    rec = dict(tokenizer=verify(),scope="eligibility for disjoint repeat only",arms={})
    for name,a in report["arms"].items():
        extra = 0
        if name.startswith("ridge"):
            extra = 1024**2+1024
        elif name.startswith(("bias","center")):
            extra = 1024
        elif name.startswith("margin"):
            extra = 2*192*1024
        count = 34540672+extra
        assert len(a["seed_means"])==(3 if extra else 1)
        quality = a["macro"][0]>=.003 and min(a[t][0] for t in ("squad","esci"))>=0 and min(a["seed_means"])>0
        assert quality==a["advance"]
        rec["arms"][name] = dict(conservative_parameters=count,quality=quality,
                                  eligible_for_repeat=quality and count<=35000000)
    return rec


if __name__=="__main__":
    import sys
    for name in sys.argv[1:]:
        p = ROOT/f"{name}.json"
        rec = gate(read(p))
        rec.update(input=sha(p),source=sha(__file__))
        save(ROOT/f"{name}_eligibility.json",rec)
        print(rec)
