# Calibration design

Answering: "do we draw a map? walls, floors, square meters, ESP placement —
then empty-room calibration?" Yes — but each piece serves a different layer,
and only one piece is required for the detectors to work at all.

## What needs what

| Output | Needs map? | Needs empty-room baseline? | Needs anchors? |
|--------|-----------|---------------------------|----------------|
| Presence | no | **yes** | no |
| Per-link disturbance | no | **yes** | no |
| Heatmap/blob *on a floor plan* | **yes** (AP + node positions) | yes | no |
| Direction of movement | yes (node positions) | yes | no |
| XY position (fingerprint) | yes | yes | **yes** (v2) |
| Zone semantics ("kuchnia") | yes (zone polygons) | — | no |

Walls and square meters are **presentation + zone labeling only** in v1. We do
NOT model RF propagation through walls (honesty rule: the heatmap is "link
disturbance rendered geometrically", not a physical RF reconstruction). The
map scale (meters) makes node distances real, which matters once
fingerprinting and direction estimation arrive.

## Phase 0 — map (one-time, ~5 min, in the web UI)

- Draw the floor plan on a canvas: rectangles/polylines for walls, set the
  scale (grid in meters). Optionally name zones (rooms).
- Place the AP and each ESP node by dragging. Node placement guidance shown in
  the UI: **not next to the AP** (lesson from the parent recordings: nodes at
  RSSI −19 dBm ≈ 1 m from TX → direct path drowns the human signal); links
  should cross the space you care about; with 3 nodes prefer a triangle
  around the main area, not a line.
- Persisted as `state/room.json`. Editable any time; editing the map does NOT
  invalidate the RF baseline (map is presentation), except moving a *node*
  marker should prompt: "did you physically move the node? → recalibrate".

## Phase 1 — empty-room baseline (~60 s per run)

"Teach the room before you teach the model" (concept from parent ADR-151; our
implementation).

1. User clicks **Calibrate** and leaves the sensed area (UI counts down).
2. Server records N seconds (default 60) per stream `(node, tx, n_sc)` and
   fits per-subcarrier Welford mean/std of gain-normalized amplitude
   (`src/baseline.py`).
3. **Quality gates** (all shown live in the UI):
   - min frame rate per node (else: node offline / bad placement),
   - motion check *during* calibration: if windowed variance spikes mid-run,
     someone moved → auto-restart the window,
   - minimum informative-subcarrier count.
4. Saved as `state/baseline-<version>.json` (timestamp, per-stream stats,
   node firmware info). The active baseline is versioned; old ones are kept.

Detectors refuse to run without a baseline — the UI shows UNCALIBRATED, never
fake output (README rule 1).

### Staleness / drift

The room changes (furniture, seasons, new devices). The server tracks a slow
statistic (e.g. overnight median motion-score ≈ 1.0 by construction); if the
quiet-time distribution drifts off the baseline, the UI shows a STALE badge
and suggests recalibration. Recalibrating is cheap (60 s) — the design goal
is that the user trusts the badge instead of wondering why detection got
worse.

## Phase 2 — anchors ("tu stoję", v2, feeds ML)

- In the UI: click a map point → stand there → capture ~20 s labeled window →
  repeat for 6–12 points spread over the area (UI shows coverage).
- Each anchor stores L1 features + the map coordinate → training set for the
  XY fingerprint model (start with kNN over per-link feature vectors; honest
  eval: leave-one-anchor-out, must beat "always predict centroid of anchors"
  per README rule 3).
- Same flow later extends to labeled activities (walking path A→B) for
  direction/count models.

## Decision (2026-07-08, Patryk): position goes straight to ML fingerprinting

The intermediate "geometric centroid from link intersections" estimator was
considered and **explicitly dropped** — it's a line-crossing sensor, not the
product goal ("chcemy wiedzieć w którym miejscu pomieszczenia stoi człowiek"),
and code we don't ultimately want. The 2D/3D heatmap remains a *link
disturbance visualization* (labeled as such in the UI); the first real
position output will come from the anchor-trained fingerprint model below.

## Why fingerprinting instead of geometric triangulation

With 2–20 single-antenna ESP32 RX nodes there is no reliable time-of-flight
or angle-of-arrival; the parent repo's own `field_localize.rs` admits a single
link cannot resolve XY. What N links *do* give is N different views of how a
body at position P perturbs multipath — a fingerprint. That degrades when the
room changes (hence baseline versioning ties anchors to the baseline they
were recorded under: **moving furniture invalidates anchors too**, UI must
say so) — accepted trade-off for v1/v2.
