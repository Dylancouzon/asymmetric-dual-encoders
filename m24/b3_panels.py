"""Remove overlap means that could reveal one user's score by subtraction."""
import sys
from b3_report import ROOT,read,save,sha,check,report

source = ROOT/"b3_external_scores.json"
dest = ROOT/"b3_panels.json"


def redacted():
    data = read(source)
    check(data==report("external"),"external replay")
    for row in data["results"].values():
        cohorts = row["cohorts"]
        for name in ("train","dev"):
            cohorts[name] = dict(n=cohorts[name]["n"])
    data["private_digest"] = sha(source)
    data["redaction"] = sha(__file__)
    return data


if __name__=="__main__":
    data = redacted()
    if len(sys.argv)==1:
        save(dest,data)
    check(read(dest)==data,"public summary")
    print("Verified supplementary panel aggregates")
