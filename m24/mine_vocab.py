"""Training documents only. Build independent vocabulary and frequent word pairs."""
import json
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

from blocks import tokenize
from judgments import exclusions,norm,key
from overlap import windows
from prepare import ROOT,ESCI,SQUAD,sha
from universal import TOK

OUT = ROOT/"doc_vocab"


def select():
    OUT.mkdir(exist_ok=False)
    tok = tokenize()
    vocab = tok.get_vocab()
    docs,questions,bags,_,products = exclusions(tok)
    forbidden = {gram for q in questions for gram in windows(q,4)}
    revisions = json.loads(Path("results/m7_trainmix_revisions.json").read_text())["datasets"]
    if revisions["tasksource/esci"]!=ESCI.parent.name or revisions["rajpurkar/squad"]!=SQUAD.parent.name:
        raise ValueError("revision")
    files = sorted(ESCI.glob("train-*.parquet"))
    if len(files)!=11:
        raise ValueError("ESCI")
    squad = SQUAD/"train-00000-of-00001.parquet"
    rec = dict(script=sha(__file__),sources={},tokenizer=TOK,excluded=sha("m24/judgments.py"),
               overlap=sha("m24/overlap.py"),docs={})
    for f in [squad,*files]:
        if sha(f)!=f.resolve().name:
            raise ValueError("source changed")
        rec["sources"][f.parent.parent.name+"/"+f.name] = f.resolve().name
    seen = set()
    words,pairs = Counter(),Counter()
    def allow(query,name):
        if int.from_bytes(key(name),"big")%50==0:
            return False
        w = norm(query)
        return bool(w and w not in questions and not windows(w,4)&forbidden and
                    tuple(sorted(tok.encode(query).ids)) not in bags)
    def add(doc):
        w = norm(doc)
        if not w or w in docs or w in questions or windows(w,4)&forbidden:
            return
        h = key(" ".join(w))
        if h in seen:
            return
        seen.add(h)
        last = None
        for word in w:
            if word.isascii() and word.isalpha() and 4<=len(word)<=32 and word not in vocab:
                words[word]+=1
            v = vocab.get(word)
            if v is None or v<999 or not word.isascii() or not word.isalpha() or len(word)<3:
                last = None
            else:
                if last is not None:
                    pairs[(last,word)]+=1
                last = word
    for row in pq.read_table(squad,columns=["context","id","question"]).to_pylist():
        if allow(row["question"],"squad-train:"+row["id"]):
            add(row["context"])
    rec["docs"]["squad"] = len(seen)
    print("paragraphs",len(seen),len(words),len(pairs),flush=True)
    keep = {}
    for p in files:
        table = pq.read_table(p,columns=["query_id","query","product_id","product_title"],
                               filters=[("product_locale","=","us"),("esci_label","in",["Exact","Irrelevant"])])
        for row in table.to_pylist():
            if row["product_id"] in products or not row["query"] or not row["product_title"]:
                continue
            k = str(row["query_id"]),row["query"]
            if k not in keep:
                keep[k] = allow(k[1],"esci-us:"+k[0])
            if keep[k]:
                add(row["product_title"])
        print(p.name,len(seen),len(words),len(pairs),flush=True)
    rec["docs"]["esci"] = len(seen)-rec["docs"]["squad"]
    names = sorted(words,key=lambda w:(-words[w],w))[:131072]
    wkeys = []
    for word,e in zip(names,tok.encode_batch_fast(names),strict=True):
        if len(e.ids)>3 and 100 not in e.ids:
            wkeys.append([word,e.ids[1:-1]])
    pkeys = [[" ".join(p),[vocab[v] for v in p]] for p in sorted(pairs,key=lambda p:(-pairs[p],p))[:65536]]
    for name,values in [("words",wkeys),("pairs",pkeys)]:
        f = OUT/(name+".json")
        f.write_text(json.dumps(values))
        rec[name] = dict(n=len(values),sha=sha(f))
        print(name,rec[name],flush=True)
    (OUT/"meta.json").write_text(json.dumps(rec,indent=2))


if __name__=="__main__":
    select()
