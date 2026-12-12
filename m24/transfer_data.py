"""T1. Only the nine public evaluation objects in PINS. No benchmark discovery."""
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
import hashlib

import json
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree
from zipfile import ZipFile
from public_words import read,save,sha

ROOT = Path("work/m24/transfer")
TASKS = ("cloud","govt","guten")
IBM = "https://raw.githubusercontent.com/IBM/mt-rag-benchmark/e0970de1b1207c2a9506adf238e6e1a22037e38a/"
GUT = "https://huggingface.co/datasets/contemmcm/gutenbench/resolve/332bace214a48e58578c2acbfa9b756f2cd96e80/data/"
PINS = {
    "cloud.zip":(IBM+"corpora/passage_level/cloud.jsonl.zip","1a97d1c8fa9bdef184edaf669680b1b5f162eb07"),
    "govt.zip":(IBM+"corpora/passage_level/govt.jsonl.zip","f76cf8ce044d077a7a284b8276fc1970feda7ae3"),
    "cloud.jsonl":(IBM+"mtrag-human/retrieval_tasks/cloud/cloud_rewrite.jsonl","ac1e23be70108c8f32831d3c36b08f21f1f15f95"),
    "govt.jsonl":(IBM+"mtrag-human/retrieval_tasks/govt/govt_rewrite.jsonl","e3f85983db08359f0066a06e45264e3656f60dca"),
    "cloud.tsv":(IBM+"mtrag-human/retrieval_tasks/cloud/qrels/dev.tsv","d5f8da65bba39af626efd5bd6d183015caa29add"),
    "govt.tsv":(IBM+"mtrag-human/retrieval_tasks/govt/qrels/dev.tsv","df107d48d8cc5bbe8986471b6649b20602a1e97f"),
    "documents.jsonl":(GUT+"documents.jsonl","66554bbc8a218a9ac7d5060a7639160868c79340"),
    "qrels.jsonl":(GUT+"qrels.jsonl","cc00bd6c5554cb479557c47621d3784fa9e8ef33"),
    "topics.jsonl":(GUT+"topics.jsonl","638fe664b24327217e1077a317cb36826476edf2"),
}
WEB = Path("work/m24/translation/eng-web_vpl.zip")
VPL = "7101ebad4b893aefb965fcb7f067cc6a93f6d6a54cfb9e71e6e6854a3ac74773"
COUNTS = {"cloud":72442,"govt":49607,"guten":2813}


def sources(download=False):
    if sha(WEB)!=VPL:
        raise ValueError("translation")
    out = {"WEB":VPL}
    for k,(url,digest) in PINS.items():
        p = ROOT/k
        if not p.exists() and download:
            temp = p.with_suffix(p.suffix+".partial")
            subprocess.run(["curl","-q","--fail","--silent","--show-error","--location","--proto","=https",
                            "--retry","2","--max-time","180","--output",str(temp),url],check=True)
            temp.rename(p)
        raw = p.read_bytes()
        if hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()!=digest:
            raise ValueError(("git blob",k))
        out[k] = sha(p)
    stamp = ROOT/"sources.json"
    if download and not stamp.exists():
        save(stamp,out)
    if read(stamp)!=out:
        raise ValueError("source receipt")
    return out


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def jsonl(stream):
    for line in stream:
        if line.strip():
            yield json.loads(line)


def key(x):
    if type(x) not in (int,str) or not str(x).strip():
        raise ValueError("id")
    return str(x)


def unique(rows):
    result = {}
    for k,t in rows:
        if key(k) in result or type(t)!=str:
            raise ValueError("duplicate id or non-text")
        result[key(k)] = t
    return result


# eBible VPL book codes in Protestant order, with USFM and OSIS aliases.
BOOKS = ("GEN EXO LEV NUM DEU JOS JDG RUT 1SA 2SA 1KI 2KI 1CH 2CH EZR NEH EST JOB PSA PRO ECC SOL "
         "ISA JER LAM EZE DAN HOS JOE AMO OBA JON MIC NAH HAB ZEP HAG ZEC MAL MAT MAR LUK JOH ACT "
         "ROM 1CO 2CO GAL EPH PHI COL 1TH 2TH 1TI 2TI TIT PHM HEB JAM 1PE 2PE 1JO 2JO 3JO JUD REV").split()
OSIS = ("Gen Exod Lev Num Deut Josh Judg Ruth 1Sam 2Sam 1Kgs 2Kgs 1Chr 2Chr Ezra Neh Esth Job Ps Prov "
        "Eccl Song Isa Jer Lam Ezek Dan Hos Joel Amos Obad Jonah Mic Nah Hab Zeph Hag Zech Mal Matt Mark "
        "Luke John Acts Rom 1Cor 2Cor Gal Eph Phil Col 1Thess 2Thess 1Tim 2Tim Titus Phlm Heb Jas 1Pet "
        "2Pet 1John 2John 3John Jude Rev").upper().split()
ALIAS = dict(zip(OSIS,BOOKS,strict=True),NAM="NAH",SNG="SOL",EZK="EZE",JOL="JOE",MRK="MAR",JHN="JOH",
             PHP="PHI",JAS="JAM",**{"1JN":"1JO","2JN":"2JO","3JN":"3JO"})


def verse(ref):
    book,c,v = ref.upper().split(".")
    return ALIAS.get(book,book),int(c),int(v)


def translation():
    if sha(WEB)!=VPL:
        raise ValueError("WEB")
    with ZipFile(WEB) as z:
        nodes = ElementTree.fromstring(z.read("eng-web_vpl.xml"))
    verses = {b:[] for b in BOOKS}
    for e in nodes:
        b = ALIAS.get(e.attrib["b"],e.attrib["b"])
        if b in verses:
            loc = int(e.attrib["c"]),int(e.attrib["v"])
            if verses[b] and verses[b][-1][0]>=loc:
                raise ValueError("order")
            verses[b].append((loc,(e.text or "").strip()))
    if any(not rows for rows in verses.values()):
        raise ValueError("missing book")
    return verses


def passages(boundaries,stats):
    books = translation()
    locs = {b:[k for k,_ in rows] for b,rows in books.items()}
    used = Counter()
    # The translation's own footnotes at ROM 16:25 and 14:26 specify this alias.
    alias = [("ROM",(14,i)) for i in range(24,27)]
    for row in boundaries:
        a,c,v = verse(row["start"])
        b,h,w = verse(row["end"])
        if a!=b or a not in books or (c,v)>(h,w):
            raise ValueError(("range",a,b,c,v,h,w))
        if (a,c,v,h,w)==("ROM",16,25,16,27):
            if [(k,t) for k,t in books[a] if (c,v)<=k<=(h,w)]!=[((16,25),"")]:
                raise ValueError("numbering changed")
            c,v,h,w = 14,24,14,26
            stats["numbering_alias"]+=1
        i,j = bisect_left(locs[a],(c,v)),bisect_right(locs[a],(h,w))
        seg = books[a][i:j]
        if not seg or not any(t for _,t in seg):
            raise ValueError(("missing passage",a,c,v,h,w))
        stats["unmatched_endpoints"]+=int(seg[0][0]!=(c,v))+int(seg[-1][0]!=(h,w))
        used.update((a,k) for k,_ in seg)
        yield row["doc_id"]," ".join(t for _,t in seg if t)
    if stats["numbering_alias"]!=1 or any(used[k]!=1 for k in alias):
        raise ValueError("ambiguous verse numbering")
    stats.update(verses=sum(map(len,books.values())),unused=sum(map(len,books.values()))-len(used),
                 repeated=sum(n>1 for n in used.values()),empty_verses=sum(not t for row in books.values() for _,t in row))


def parse(name):
    stats = Counter()
    if name=="guten":
        def rows(k):
            return list(jsonl((ROOT/(k+".jsonl")).read_bytes().splitlines()))
        topics,judged = rows("topics"),rows("qrels")
        if len(topics)!=2170 or len(judged)!=10753:
            raise ValueError("GutenBench counts")
        docs = unique(passages(rows("documents"),stats))
        queries = unique((r["id"],r["text"]) for r in topics)
        levels = {key(r["id"]):int(r["level"]) for r in topics}
        if Counter(levels.values())!={1:1446,2:407,3:214,4:103}:
            raise ValueError("levels")
        links = [(r["topic_id"],r["doc_id"],r["relevance"]) for r in judged]
    elif name in ("cloud","govt"):
        with ZipFile(ROOT/(name+".zip")) as z:
            [member] = [k for k in z.namelist() if Path(k).name==name+".jsonl" and "__MACOSX" not in k]
            with z.open(member) as stream:
                docs = unique((r["_id"],r["text"]) for r in jsonl(stream))
        with (ROOT/(name+".jsonl")).open("rb") as stream:
            queries = unique((r["_id"],r["text"]) for r in jsonl(stream))
        levels = {k:0 for k in queries}
        with (ROOT/(name+".tsv")).open(encoding="utf-8-sig") as stream:
            links = [(r["query-id"],r["corpus-id"],r["score"]) for r in csv.DictReader(stream,delimiter="\t")]
    else:
        raise ValueError(name)
    if len(docs)!=COUNTS[name]:
        raise ValueError(("size",name,len(docs)))
    return align(docs,queries,levels,links,stats)


def align(docs,queries,levels,links,stats):
    doc = sorted(docs)
    index = {k:i for i,k in enumerate(doc)}
    labels = {k:{} for k in queries}
    for q,d,g in links:
        q,d = key(q),key(d)
        if q not in labels or d not in index or float(g) not in (0,1,2):
            raise ValueError(("bad link",q in labels,d in index))
        j,v = index[d],int(float(g))
        stats["duplicate_labels"]+=int(j in labels[q])
        if labels[q].setdefault(j,v)!=v:
            raise ValueError("conflicting grades")
    ids = sorted(k for k in labels if any(labels[k].values()))
    texts = [docs[k] for k in doc]
    qtext = [queries[k] for k in ids]
    if not ids or any(not t.strip() for t in qtext):
        raise ValueError("query coverage")
    gold = [labels[k] for k in ids]
    level = [levels[k] for k in ids]
    stats.update(dict(documents=len(doc),blank=sum(not t.strip() for t in texts),duplicate_text=len(doc)-len(set(texts)),
                      queries=len(ids),no_positive=len(queries)-len(ids),duplicate_query=len(ids)-len(set(qtext)),
                      labels=len(links)))
    info = dict(stats=dict(stats),doc_ids=digest(doc),doc_text=digest(texts),query_ids=digest(ids),
                questions=digest(qtext),grades=digest(gold),levels=digest(level))
    return texts,ids,qtext,gold,level,info


if __name__=="__main__":
    if sys.argv[1:]!=["prepare"]:
        raise SystemExit("prepare")
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True)
    inputs = sources(True)
    for name in TASKS:
        doc,*_,info = parse(name)
        path = ROOT/(name+".docs.json")
        if not path.exists():
            save(path,doc)
        if sha(path)!=hashlib.sha256(json.dumps(doc,indent=2).encode()).hexdigest():
            raise ValueError("job")
        print(name,info,sha(path))
