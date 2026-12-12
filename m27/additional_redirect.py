"""Resolve renamed English FAQ slugs with the same publisher and numeric ID."""
import re, time, json, subprocess
from urllib.parse import urlsplit
from additional_fetch import ROOT, get, HOST

def resolve():
    state = [json.loads(x) for x in (ROOT/"cfpb.jsonl").read_text().splitlines()]
    log = ROOT/"heads.jsonl"
    prior = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    if prior:
        raise RuntimeError("one canonical pass")
    urls = []
    for rec in state:
        if rec["status"]!="301":
            continue
        if len(state)+5+len(prior)+len(urls)+2>200:
            break
        time.sleep(1.05)
        response = subprocess.run(["curl","-sSI","--max-time","10","--proto","=https",
                        "https://"+HOST["cfpb"]+rec["path"]],capture_output=True)
        text = response.stdout.decode("latin1")
        assert not re.search(r"HTTP/\S+ (429|403)",text)
        match = re.search(r"^location: (\S+)",text,re.M|re.I)
        new = ""
        if match:
            loc = urlsplit(match[1])
            if (loc.netloc in ("",HOST["cfpb"]) and loc.scheme in ("","https")
                and not loc.query and not loc.fragment
                and re.fullmatch("/ask-cfpb/[a-z0-9-]+-en-"+rec["path"].split("-en-")[-1],loc.path)):
                new = loc.path
                urls.append((rec["topic"],new))
        prior.append(dict(old=rec["path"],new=new))
        with log.open("a") as f:
            print(json.dumps(prior[-1]),file=f)
    print(len(state),len(prior),len(urls))
    get("cfpb",urls)

if __name__=="__main__":
    resolve()
