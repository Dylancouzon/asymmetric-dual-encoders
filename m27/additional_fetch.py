"""One bounded pass over explicit publisher indexes. No external navigation."""
from pathlib import Path
from urllib.robotparser import RobotFileParser
import subprocess, time, re, os, json, hashlib, sys

ROOT = Path("work/m27/additional")
HOST = {"irs":"www.irs.gov","cfpb":"www.consumerfinance.gov"}
os.umask(0o077)

def get(site, urls):
    host = HOST[site]
    robots = RobotFileParser()
    robots.parse((ROOT/(host+".robots")).read_text().splitlines())
    log = ROOT/(site+".jsonl")
    state = [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
    # Reserve room for each initial robots, landing and sample fetch.
    count = len(state)+4
    used = sum(x["bytes"] for x in state)+1200000
    for category, path in urls:
        if any(x["path"]==path for x in state):
            continue
        assert re.fullmatch(r"/(?:faqs|consumer-tools|ask-cfpb)/[a-z0-9/-]+",path)
        url = "https://"+host+path
        assert robots.can_fetch("*",url)
        if count>=200 or used+600000>40000000:
            break
        time.sleep(1.05)
        name = f"{site}{count}.html"
        p = ROOT/name
        code = subprocess.run(["curl","-fsS","--max-time","12","--max-filesize","600000",
                               "--proto","=https", "-w","%{http_code}",url,"-o",str(p)],capture_output=True)
        raw = p.read_bytes() if p.exists() else b""
        ok = not code.returncode and code.stdout==b"200"
        item = dict(topic=category,path=path,name=name,bytes=len(raw),ok=ok,
                    sha=hashlib.sha256(raw).hexdigest(),status=code.stdout.decode())
        with log.open("a") as f:
            print(json.dumps(item),file=f)
        state.append(item)
        count += 1
        used += len(raw)
        if count%10==0 or not ok:
            print(site,count,used,code.stdout)
        if code.stdout in (b"429",b"403"):
            raise RuntimeError("publisher limit")
    return state

def fetch():
    irs = (ROOT/"irs.html").read_text()
    paths = sorted(set(re.findall('href="(/faqs/[a-z0-9-]+)"',irs)))
    get("irs",[(p.split("/")[-1],p) for p in paths if p!="/faqs/other"])
    cfpb = (ROOT/"cfpb.html").read_text()
    categories = sorted(set(re.findall('href="(/consumer-tools/[a-z0-9-]+/)"',cfpb)))
    state = get("cfpb",[(p.split("/")[-2],p) for p in categories])
    lists = []
    for rec in state:
        if not rec["ok"] or not rec["path"].startswith("/consumer-tools/"):
            continue
        page = (ROOT/rec["name"]).read_text()
        paths = sorted(set(re.findall('href="(/ask-cfpb/[a-z0-9-]+-en-[0-9]+/)"',page)))
        lists.append([(rec["topic"],p) for p in paths])
    urls = [row[i] for i in range(max(map(len,lists))) for row in lists if i<len(row)]
    print("CFPB planned",len(set(p for _,p in urls)))
    for card in cfpb.split('<article class="m-card">')[1:]:
        topic = re.search('href="/consumer-tools/([a-z0-9-]+)/"', card)
        if topic:
            urls.extend((topic[1],path) for path in re.findall('href="(/ask-cfpb/[a-z0-9-]+-en-[0-9]+/)"',card.split("</article>")[0]))
    get("cfpb",urls)

if __name__=="__main__":
    fetch()
