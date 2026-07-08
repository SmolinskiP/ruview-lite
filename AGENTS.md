# Agent instructions — ruview-lite

Read `README.md` first (mission, rules, architecture), then the tail of
`docs/JOURNAL.md` for current state. The JOURNAL is the single source of truth
for what has been done and why — **append an entry for every work session**
(date, what changed, measured results, open questions). Data formats are in
`docs/DATA-FORMAT.md`.

Hard rules (do not relax, see README "Non-negotiable rules" for why):
- No fabricated/simulated data on production paths unless visibly tagged.
- No metric without its protocol (dataset, split, normalization).
- Trained models must beat a dumb baseline on held-out data or don't ship.
- The node count is dynamic (2..20+). Never hardcode node IDs or node count.
- Keep it small. This project exists because the parent repo has 275k lines
  of unauditable code. Prefer editing existing files over adding new ones.

Context: parent repo (one dir up) is `ruvnet/RuView` — a mix of real firmware
+ recordings and huge AI-generated bloat; its Python v1 was publicly audited
as fake (see JOURNAL 2026-07-08). We reuse only what we verified ourselves.

Owner: Patryk (SmolinskiP). Discussion language: Polish; code/docs: English.
