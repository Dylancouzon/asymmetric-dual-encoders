"""Parse only agency-authored FAQ prose. Never execute downloaded content."""
from html.parser import HTMLParser
from pathlib import Path
import re, hashlib, sys, json
from collections import Counter
from additional_fetch import ROOT

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def norm(s):
    return " ".join(re.findall("[a-z0-9]+",s.lower()))

class Prose(HTMLParser):
    def __init__(self):
        super().__init__()
        self.data = []
        self.skip = []
    def handle_starttag(self,tag,attrs):
        if tag in ("script","style","button","aside","svg","iframe","video","h1","h2","h3","h4","h5","h6","figure","form"):
            self.skip.append(tag)
        elif tag in ("p","li","br","tr","td","div"):
            self.data.append(" ")
    def handle_endtag(self,tag):
        if self.skip and self.skip[-1]==tag:
            self.skip.pop()
    def handle_data(self,s):
        if not self.skip:
            self.data.append(s)

def clean(s):
    p = Prose()
    p.feed(s)
    return " ".join("".join(p.data).split())

def rows(site,html):
    if site=="irs":
        for x in html.split('<div class="accordion-item">')[1:]:
            q = re.search(r'<button[^>]*>(.*?)</button>',x,re.S)
            a = re.search(r'<h4>Answer:\s*</h4>(.*?)(?:<h4>|</div>\s*</div>\s*</div>\s*</div>\s*</div>)',x,re.S)
            if q and a:
                yield clean(q[1]),clean(a[1])
    else:
        if 'content="ask-cfpb/answer-page.html"' not in html:
            return
        q = re.search('<h1>(.*?)</h1>',html,re.S)
        if not q:
            return
        body = html[q.end():]
        start = body.find("answer-text")
        if start<0:
            return
        depth = 1
        for match in re.finditer(r"</?div\b",body[start:]):
            depth += -1 if match[0]=="</div" else 1
            if not depth:
                body = body[:start+match.start()]
                break
        else:
            return
        # Stop before social widgets. Only extract authored text blocks and list items.
        body = re.sub(r'<(?:aside|figure|blockquote)\b.*?</(?:aside|figure|blockquote)>','',body,flags=re.S)
        prose = re.findall(r'<(p|li)\b[^>]*>(.*?)</\1>',body,re.S)
        yield clean(q[1])," ".join(clean(v) for _,v in prose).strip()

def prepare(site):
    qs,ans = set(),set()
    data = []
    why = Counter()
    for line in (ROOT/(site+".jsonl")).read_text().splitlines():
        rec = json.loads(line)
        if not rec["ok"] or rec["path"].startswith("/consumer-tools/"):
            continue
        page = ROOT/rec["name"]
        assert digest(page)==rec["sha"]
        pairs = list(rows(site,page.read_text()))
        if not pairs:
            why["empty page"] += 1
        for q,a in pairs:
            nq,na = norm(q),norm(a)
            if "?" not in q or len(q.split())<4 or len(a.split())<15:
                why["length"] += 1
            elif nq in qs or na in ans or nq in na:
                why["duplicate"] += 1
            elif re.search(r'©|®|™|copyright|excerpt|reprinted|adapted from|courtesy of|reproduced|all rights reserved|with permission|provided by|source:|authored by|written by|quoted from|[“"][^”"]{80,}[”"]',q+" "+a,re.I):
                why["rights flag"] += 1
            else:
                qs.add(nq)
                ans.add(na)
                data.append(dict(topic=rec["topic"],q=q,a=a,path=rec["path"]))
    print(site,len(data),Counter(t["topic"] for t in data),why)
    if len(data)>=80 and len(set(t["topic"] for t in data))>=8:
        (ROOT/(site+".json")).write_text(json.dumps(data,ensure_ascii=False))

if __name__=="__main__":
    prepare(sys.argv[1])
