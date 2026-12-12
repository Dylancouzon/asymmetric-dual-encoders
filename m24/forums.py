"""Two reduced, previously used M7 development forums only."""
import hashlib
import json
from pathlib import Path

import prepare

FORUMS = ("physics", "programmers")


def forum(name):
    if name not in FORUMS:
        raise ValueError(name)
    path = Path("work/dev") / f"cqadup-{name}.json"
    data = json.loads(path.read_text())
    texts = dict(zip(data["doc_ids"], data["doc_texts"],strict=True))
    ids = data["q_ids"]
    rel = data["qrels"]
    pos = {d for q in ids for d,g in rel[q].items() if g>0}
    if len(texts) != len(data["doc_ids"]) or len(pos)>4096 or not pos.issubset(texts):
        raise ValueError("bad document set")
    extra = sorted(set(texts)-pos,key=lambda d:hashlib.sha256(d.encode()).digest())
    docs = sorted(pos | set(extra[:4096-len(pos)]))
    index = {d:i for i,d in enumerate(docs)}
    gold = [sorted(index[d] for d,g in rel[q].items() if g>0) for q in ids]
    note = dict(n_docs=len(docs),n_queries=len(ids),positives=len(pos),
                sources={str(path):prepare.sha(path)},forum_script=prepare.sha(__file__))
    return [texts[d] for d in docs], data["q_texts"], ids, gold, note


if __name__ == "__main__":
    prepare.dataset = forum
    for name in FORUMS:
        prepare.make(name)
