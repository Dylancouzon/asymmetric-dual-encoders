#!/bin/sh
# Rebuild the manuscript from m15/PAPER.md: sh m15/latex/build.sh
set -eu
cd "$(dirname "$0")"
mkdir -p figures
cp ../figures/manuscript/*.png figures/

python3 - <<'PY'
import json
import re
from pathlib import Path

source = Path("../PAPER.md").read_text()
title_line, body = source.split("\n", 1)
title = title_line.removeprefix("# ")
roster = json.loads(Path("../AUTHORS.json").read_text())
names = [author["name"] for author in roster["authors"]]
byline = ", ".join(names[:-1]) + ", and " + names[-1]
metadata = {"title": title, "author": byline, "lang": "en", "secnumdepth": 0}
header = "\n".join(f"{name}: {json.dumps(value)}" for name, value in metadata.items())

# Let LaTeX keep images and their printed captions together.
body = re.sub(
    r"!\[[^\n]*\]\(figures/manuscript/([^\n()]+)\)\n\n\*\*Figure B?\d+\.\*\* ([^\n]+)",
    lambda match: f"![{match[2]}](figures/{match[1]}){{width=100%}}",
    body,
)
body = re.sub(
    r"(?m)^\*\*Table \d+\.\*\* ",
    "Table: ",
    body,
)
exponents = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
body = re.sub(
    r"10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
    lambda match: "$10^{" + match[1].translate(exponents) + "}$",
    body,
)
body = body.replace("λ", r"$\lambda$")
Path("paper.md").write_text(f"---\n{header}\n---\n{body}")
PY

pandoc paper.md --standalone --from markdown+tex_math_dollars+pipe_tables --to latex \
  -V documentclass=article -V fontsize=10pt -V geometry:margin=1in \
  -V colorlinks=true -o paper.tex

python3 - <<'PY'
import json
import re
import sys
from pathlib import Path

paper = Path("paper.tex")
text = paper.read_text()
roster = json.loads(Path("../AUTHORS.json").read_text())


def tex(value):
    special = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(special.get(c, "\\" + c if c in "&%$#_{}" else c) for c in value)


authors = roster["authors"]
if not authors:
    sys.exit("AUTHORS.json lists no authors")
users = []
for author in authors:
    user, at, domain = author["email"].partition("@")
    if not (at and user and domain) or "@" in domain:
        sys.exit(f"Bad email for {author['name']}: {author['email']!r}")
    users.append((user, domain))
if len({domain for _, domain in users}) != 1:
    sys.exit("The byline groups emails under one domain, but AUTHORS.json has several")
names = r" \quad ".join(tex(author["name"]) for author in authors)
emails = r"\{" + ", ".join(tex(user) for user, _ in users) + r"\}@" + tex(users[0][1])
byline = (r"\author{" + names + r"\\[1ex]" + tex(roster["affiliation"])
          + r"\\[0.5ex]{\small\texttt{" + emails + "}}}")
# Pandoc may wrap a long author list over several lines, so match up to the closing brace.
text, count = re.subn(r"\\author\{[^{}]*\}", lambda _: byline, text, count=1)
if count != 1:
    sys.exit("Could not find the author line in paper.tex")
text = text.replace(
    r"\begin{document}",
    "\n".join((r"\usepackage{float,needspace}", r"\widowpenalty=10000",
               r"\clubpenalty=10000", r"\begin{document}")),
)
text = text.replace(r"\begin{figure}", r"\begin{figure}[H]")
# pdflatex, which arXiv uses, has no Unicode minus sign.
text = text.replace("\u2212", r"\ensuremath{-}")
text = text.replace(
    r"\subsection{Appendix B.",
    "\n".join((r"\setcounter{figure}{0}", r"\renewcommand{\thefigure}{B\arabic{figure}}",
               r"\subsection{Appendix B.")),
)
table_starts = text.split(r"\begin{longtable}")
assert len(table_starts) == 4, "Expected three manuscript tables"
text = table_starts[0] + "".join(
    rf"\Needspace{{{rows}\baselineskip}}" + "\n" + r"\begin{longtable}" + section
    for rows, section in zip((12, 16, 11), table_starts[1:])
)
text = text.replace("Against BM25, the lexical baseline,",
                    r"\Needspace{12\baselineskip}" + "\nAgainst BM25, the lexical baseline,")
text = text.replace(r"\textbf{Lookup table.}",
                    r"\Needspace{9\baselineskip}" + "\n" + r"\textbf{Lookup table.}")
paper.write_text(text)
PY

tectonic -X compile paper.tex --keep-logs > build.log 2>&1 || { tail -30 build.log; exit 1; }
echo "built $(pwd)/paper.pdf"
