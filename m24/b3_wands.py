"""Known Wayfair WANDS shopping diagnostic. Only the three fixed evaluation files."""
import csv
import hashlib
import io
from pathlib import Path
import subprocess

REV = "3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5"
FILES = {
    "product":(90621131,"a415f7295dc0d90b3163ef606da611a4e9ddeca8"),
    "query":(19942,"acb3c1f4cf1b775f494225afec79ec2163fc3e03"),
    "label":(5736234,"2c09a0d7b1f77f6040deb5873b5a90b8ef1e3ae9")
}


def table(root,name,n):
    p = root/(name+".csv")
    size,h = FILES[name]
    if not p.exists():
        url = f"https://raw.githubusercontent.com/wayfair/WANDS/{REV}/dataset/{name}.csv"
        tmp = p.with_suffix(".part")
        subprocess.run(["curl","-q","-fsSL","--proto","=https","--max-time","180","--retry","2",
                        "--max-filesize",str(size),"-o",str(tmp),url],check=True)
        target = tmp
    else:
        target = p
    raw = target.read_bytes()
    if len(raw)!=size or hashlib.sha1(f"blob {size}\0".encode()+raw).hexdigest()!=h:
        raise ValueError("WANDS blob")
    if target!=p:
        target.rename(p)
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"),newline=""),delimiter="\t")
    count = 0
    for row in reader:
        if None in row or None in row.values():
            raise ValueError("WANDS column count")
        count+=1
        yield row
    if count!=n:
        raise ValueError(("WANDS row count",name,count))


def load(root:Path, *, upper=False):
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    docs,queries,gold = {},{},{}
    for group,table_name,idkey,key,n in ((docs,"product","product_id","product_name",42994),
                                         (queries,"query","query_id","query",480)):
        for r in table(root,table_name,n):
            i = table_name+":"+r[idkey]
            if not r[idkey].strip() or not r[key].strip() or i in group:
                raise ValueError("WANDS missing or duplicate")
            group[i] = r[key]
    conflicts = {}
    for r in table(root,"label",233448):
        q,d = "query:"+r["query_id"],"product:"+r["product_id"]
        grade = {"Exact":2,"Partial":1,"Irrelevant":0}[r["label"]]
        if q not in queries or d not in docs:
            raise ValueError("WANDS missing ID")
        prior = gold.setdefault(q,{}).setdefault(d,grade)
        if prior!=grade:
            conflicts.setdefault((q,d),set()).update((prior,grade))
            gold[q][d] = (max if upper else min)(prior,grade)
    if (len(conflicts)!=14 or len({q for q,d in conflicts})!=14
            or sum(v=={1,2} for v in conflicts.values())!=9
            or sum(v=={0,1} for v in conflicts.values())!=5
            or sum(map(len,gold.values()))!=231873):
        raise ValueError("WANDS label inventory")
    if set(gold)!=set(queries):
        raise ValueError("WANDS query coverage")
    return list(docs),list(docs.values()),list(queries),list(queries.values()),gold
