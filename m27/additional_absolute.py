"""Include same-host links missed by the root-relative matcher."""
import re,json
from additional_fetch import ROOT,get
state = [json.loads(s) for s in (ROOT/"cfpb.jsonl").read_text().splitlines()]
heads = (ROOT/"heads.jsonl").read_text().splitlines()
seen = {x["path"].rstrip("/").split("-en-")[-1] for x in state}
lists = []
for r in state:
    if not r["path"].startswith("/consumer-tools/"):
        continue
    page = (ROOT/r["name"]).read_text()
    paths = set(re.findall(r'href="(?:https://www\.consumerfinance\.gov)?(/ask-cfpb/[a-z0-9-]+-en-[0-9]+/?)"',page))
    lists.append([(r["topic"],p) for p in sorted(paths)])
urls = []
for i in range(max(map(len,lists))):
    for rows in lists:
        if len(rows)<=i:
            continue
        topic,p = rows[i]
        key = p.rstrip("/").split("-en-")[-1]
        if key not in seen:
            urls.append((topic,p))
            seen.add(key)
budget = 200-len(state)-len(heads)-5
print(len(urls),budget)
get("cfpb",urls[:max(0,budget)])
