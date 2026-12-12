"""Compare pinned corpus order and text against historical hashes, before encoding."""
import hashlib
import json
from pathlib import Path
import sys
import beir_docs as docs

PROOF = Path("m24/beir_order.json")


def prepare():
    old = docs.io.read(Path("results/m20_corpus_pins.json"))
    reserved = docs.io.read(Path("results/eval_manifest.json"))["m7_untouched_final"]
    pairs = docs.pinned_corpora()
    if set(old)&set(reserved) or set(old)|set(reserved)!=set(pairs):
        raise ValueError("inventory")
    pins = {}
    for name,row in pairs.items():
        src = (old if name in old else reserved)[name]
        if src["n_docs"]!=row["count"] or src.get("hf_revision",row["revision"])!=row["revision"]:
            raise ValueError(name)
        pins[name] = [src["corpus_ids_sha256"],src["corpus_text_sha256"]]
    with PROOF.open("x") as stream:
        json.dump(pins,stream,indent=2)
        stream.write("\n")


def check(name):
    row = docs.pinned_corpora()[name]
    root = Path("work/m24/b1")/name
    src = docs.source_files(root,row)
    digests = [hashlib.sha256(b"[") for _ in range(2)]
    n = 0
    for pair in docs.corpus_rows(src,1024):
        for digest,value in zip(digests,pair,strict=True):
            if n:
                digest.update(b", ")
            digest.update(json.dumps(value).encode())
        n+=1
    for digest in digests:
        digest.update(b"]")
    if n!=row["count"] or [d.hexdigest() for d in digests]!=docs.io.read(PROOF)[name]:
        raise ValueError((name,"historical order or text mismatch"))
    print(name,n,"matched historical ID and text digests",flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        prepare()
    else:
        check(sys.argv[1])
