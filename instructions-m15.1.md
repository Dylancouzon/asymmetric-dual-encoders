# M15.1 — teacher anisotropy and centering

**Created 2026-12-11 on Dylan's request.** A small exploratory analysis for the M15 paper, under M15's privileges (no method review needed; every result labelled exploratory; reserved-four read ban and `results/perquery.json` rule stand).

## Question

The paper says a teacher's own retrieval score does not predict how well its fitted lookup table retrieves, and gives no mechanism. Does teacher anisotropy (a large shared mean direction in the query vectors) explain which teachers transfer? Does centering help most teachers?

## Decision it enables

If an anisotropy or centered-fidelity measure predicts table quality, the paper gains a mechanism and a cheap pre-fit check. If centering raises most tables, the paper gains a zero-cost fix (absorbable into the table). If neither holds, the paper can say anisotropy was tested and does not explain the spread.

## Method

`m15/MEASUREMENTS.md` E26. Script `m15src/m15_1_isotropy.py`. Time cap: one Mac night; no cloud spend.

## Exit

`results/m15_1_isotropy.json`, an E26 evidence card, a LEARNINGS entry, a LOG line, and a short recommendation to Dylan on paper text. State in `m15.1/STATUS.md`.
