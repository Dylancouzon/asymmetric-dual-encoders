# Project roadmap

Reset 2026-09-10 on Dylan's request and extended by later owner-directed work. This changes scope
and navigation, not results, registered constants or access rules. **M24 and [M27](m27/STATUS.md) closed with Zero V1 retained.** **M20 is the archive milestone** (opened 2026-09-16 under R22, evaluation-only), but its measurement work is finished:
stages A, B and C are complete and only the archive (stage D) remains, blocked on object storage.
**M22 (official release) is ready but deferred by Dylan (2026-10-07).** Object storage blocks M22's
storage-retirement recommendation, not card preparation, staging, verification or release
(Sol, 2026-09-23). **M23 is complete:** FastEmbed 0.9.0 includes the model registrations (#751) and dtype fix (#754); #752 is closed. M19 closed at its development-judgment boundary
with confirmation sealed and released Zero v1 retained.

| Milestone | Deliverable | State / entry point |
|---|---|---|
| M0–M6 | Baselines, methodology, first Edge prototype | Closed; `research/m1-m6-findings.md` |
| M7 | Frozen zero table and confirmatory measurement | Closed, missed dense bar; `m7/STATUS.md` |
| M8 | Table-improvement probes | Closed; `m8/FINDINGS.md` |
| M9 | First nano build | Stopped/frozen, final close-out pending M13; `m9/STATUS.md` |
| M10 | Data, harness preparation and box recipe screen | Closed at this scope; `m10/STATUS.md` |
| M11 | Zero/document models and serving ports | Closed in repo record; `m11/STATUS.md` |
| M12 | Qdrant fusion audit | Closed; `m12/FINDINGS.md` |
| M13 | Cloud E, build, final evaluation and cost frontier | Planned historical track, not current execution; `m13/STATUS.md`, `instructions-m13.md` |
| M14 | Nano research preview (own Hub account, custom FastEmbed branch) | **Closed 2026-09-15**, published at revision `6bb167dc`; `m14/STATUS.md` |
| M15 | Whitepaper (research paper, arXiv preprint) and evidence package | **Active on branch `m15-whitepaper`**: draft v22, experiments complete, internal review Google Doc prepared. Owner/coauthor review, fit-list and passage-identifier archival, and publication checks remain. `m15/HANDOFF.md`, `m15/REVISION_PLAN_V22.md` |
| M15.1 | Teacher anisotropy and centering: does isotropy explain which teachers transfer, and does centering help? | **Complete 2026-12-11**, exploratory, 26 towers; centering raised 24 of 26 fitted tables; `instructions-m15.1.md`, `m15.1/STATUS.md` |
| M16 | Image-model scoping | Unscheduled; `instructions-m16.md` |
| M17 | Zero v1.1: vocabulary and modest quality improvement | **Closed 2026-09-12, negative result** (`no_survivor`: no screen arm met eligibility vs v1; zero v1 stays shipped); `m17/STATUS.md` |
| M18 | Internal Qdrant project-memory system and specialized Zero | **Closed 2026-09-13** (`SYSTEM_READY` + `ENCODER_NO_IMPROVEMENT`); `m18/STATUS.md` |
| M19 | Deterministic short-query Zero feasibility | **Closed 2026-09-13** as `SYSTEM_READY` + `ENCODER_INCONCLUSIVE`; development result label-sensitive, confirmation sealed, Zero v1 retained; `m19/STATUS.md` |
| M20 | Reserved four + BEIR-15 descriptive evaluation, eight-system roster, dataset/vector archive | **Active**; stages A+B complete 2026-09-19 (reserved access SPENT, `m8-reserved-spent`), **stage C complete 2026-09-23** (`results/m20_beir15_run.json`); only stage D remains, blocked on object storage; `m20/STATUS.md`, `m20/FINDINGS.md`, `instructions-m20.md` |
| M21 | Research-preview polish: cards, one benchmark table, README, plain-English page, Nano float64, FastEmbed PR-readiness | **Closed 2026-09-15**; cards published, `constella-research-preview` branch pushed; `m21/STATUS.md` |
| M22 | Official Nano release: card revision with M20 tables, verification, storage-retirement request | **Deferred by owner (2026-10-07)**; measurements are complete, object storage blocks storage retirement only. `instructions-m22.md` |
| M23 | Upstream FastEmbed PRs (padding, dtype, registrations) | **Complete, verified 2026-10-07**: padding fixed upstream; registrations #751 and dtype fix #754 included in FastEmbed 0.9.0 on PyPI. `instructions-m23.md`, `m22/UPSTREAM_FASTEMBED.md` |
| M24 | Constella Zero V2 on the frozen Stella index | **Closed 2026-12-12. Keep V1.** [Handoff](m24/HANDOFF.md), [status](m24/STATUS.md), [log](m24/LOG.md) |
| M25 | Nano V2, same Stella index | [Round two complete](m25/ROUND2_FINDINGS.md). Keep Nano. M6 gained +0.00433 on disjoint development. No external confirmation. [First decision](m25/FINDINGS.md), [instructions](instructions-m25.md), [status](m25/STATUS.md), [log](m25/ROUND2_LOG.md) |
| M26 | Standalone Nano and compatible document updates | Separate worktree on `m26-constella`. See m26/STATUS.md there. |
| M27 | New general-purpose Zero query architectures | **Closed 2026-12-12. Keep V1.** [Status](m27/STATUS.md), [findings](m27/FINDINGS.md), [log](m27/LOG.md), [original mandate](instructions-m27.md) |

## Migration map

| Previous scope / number | Current owner |
|---|---|
| M10.0–M10.2 completed data / box screening | M10, closed |
| Pending E arms, M10.3 build, M10.4 judging, LoTTE, costs | M13 |
| M13 nano release | M14 preview (R20), M20 official release |
| M14 reserved four, BEIR-18, upstream FastEmbed PR | M20 (R20, 2026-09-15) |
| M20 official release; M20 upstream FastEmbed PR; "BEIR-18" | M22; M23; BEIR-15 in M20 (R22, 2026-09-16) |
| M14 paper | M15 |
| M15 image model | M16 |
| M16 better-zero ideas | M17 |

Historical documents and review-finding IDs keep their old numbers; the original future mandates
are in `research/archive/m10-cleanup-2026-09-10/`. Current root mandates use the new numbers.
Code (`m10src`), results, registries, freezes and spent tags retain their experiment identities.

M13 follows one ordered runbook: prepare executors → cloud E → applicable **pre-build LoTTE**
gate → build/freeze → final quality/cost measurement. No protected access follows merely from
merging M10. M9 close-out must wait until every recipe decision is fixed.

Harness improvements are ordinary maintenance (`HARNESS.md`), not another milestone. Optional
CURE/MS MARCO reads, new losses, doc2query aliases and teacher co-adaptation do not block the build.
Project audit: `PROJECT_STATUS.md`. Research lessons: `m10/FINDINGS.md`. Cross-milestone
post-mortem of M17–M19: `research/m17-m19-postmortem-2026-09-13.md`.
