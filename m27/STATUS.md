# M27. Constella Zero architecture research

**M27 closed on December 12, 2026. Keep Zero V1.** No candidate advanced to confirmation or release. See [findings](FINDINGS.md), [methods and decisions](LOG.md), and [private query instructions](CODEMAP.md#december-12-experiments).

Lean gained +0.01077 and joint +0.01172 in equal-task exact nDCG@10 across the four exposed tasks. Neither uses dedicated whole-word entries. Lean retained more of its advantage on edited queries. Both lost on Economics. Both exceeded 50 MB added RSS. The background-load timings exposed long-query tail regressions. No deployment clearance.

**Stopped after [R11](restore.json).** Returning to V1 token rows nearly removed the Economics loss but reduced the original four-task gain to +0.00694. Restoring only common rows left +0.01064 and no clear gain over Lean. The +0.015 fresh-domain target remains untested. Confirmation remains sealed. No further runs are planned.
