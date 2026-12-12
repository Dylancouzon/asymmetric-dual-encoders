"""Pin only the public corpus objects from the pre-existing M20 source revisions."""
import hashlib,json,requests,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def catalogue(row):
    repo,rev=row["source"],row["revision"]
    response=requests.get(f"https://huggingface.co/api/datasets/{repo}/revision/{rev}",params={"blobs":"true"},timeout=40)
    response.raise_for_status()
    data=response.json()
    if data["sha"]!=rev:
        raise ValueError(repo)
    files={}
    for v in data['siblings']:
        p=v['rfilename']
        if not re.fullmatch(r"corpus/corpus-\d{5}-of-\d{5}\.parquet|corpus\.jsonl",p):
            continue
        files[p]=dict(size=v['size'],sha=v['lfs']['sha256'] if 'lfs' in v else None,git=v['blobId'])
    if not files:
        raise ValueError((repo,"no corpus", [v["rfilename"] for v in data['siblings'] if 'corpus' in v['rfilename']]))
    return dict(source=repo,revision=rev,files=files)

def build():
    m=Path("results/m20_archive_manifest.json")
    r=Path("m20/beir15_registry.json")
    old=json.loads(m.read_text())
    registry=json.loads(r.read_text())
    roster={v['key']:v for v in registry['datasets'] if v['key']!='cqadupstack'}
    roster.update({"cqadup-"+k:v for k,v in registry["cqadupstack"]["forums"].items()})
    if set(roster)!=set(old["required_corpora"]) or len(roster)!=26:
        raise ValueError("inventory")
    with ThreadPoolExecutor(3) as pool:
        data=dict(zip(roster,pool.map(catalogue,roster.values()),strict=True))
    for k,row in data.items():
        parts=[f["bytes"]-128 for p,f in old['files'].items() if p.startswith(f"vectors/stella-ffeb2b7e/{k}/shard_")]
        if not parts or any(v%2048 for v in parts) or row['revision']!=old['datasets'][k]['revision']:
            raise ValueError(k)
        row['count']=sum(parts)//2048
        print(k,row["count"],len(row["files"]))
    with open("m24/beir_documents.json","x") as f:
        json.dump(dict(source=sha(__file__),archive=sha(m),registry=sha(r),data=data),f,indent=2)
        f.write("\n")

if __name__=="__main__":
    build()
