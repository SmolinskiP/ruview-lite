# ruview-lite

Small, honest WiFi-CSI human sensing. Built by extracting the ~2% of the parent
[RuView](https://github.com/ruvnet/RuView) repo that is real and verified, and
rewriting the rest from scratch.

## Mission

Given N ESP32 nodes (N is arbitrary — 2 works, 20 works) passively extracting
WiFi CSI from the home AP's traffic, produce in a live web visualization:

| Goal | Feasibility | Approach |
|------|-------------|----------|
| Human presence | plausible, must be validated per room | deviation from empty-room CSI baseline plus labeled empty/occupied captures |
| Disturbance features | available | per-node/per-window CSI amplitude/phase features; not a position estimate by themselves |
| Approx. XY / occupancy blob | research path, not shipped yet | supervised fingerprinting from calibration anchors; output only after held-out eval beats baselines |
| Direction of movement | possible later with enough rate + labels | temporal ordering of validated occupancy features, not raw link animations |
| 1 vs 2 persons | hard, later | needs multi-person labeled data; no "always one person" assumption |
| Avatar | presentation only | a figure may be placed at a validated model output — **never** at a heuristic midpoint |

**Explicitly out of scope:** skeleton/pose reconstruction from CSI. The parent
project's own honest measurement (camera-supervised, held-out) reached PCK@0.10
≈ 59.5% vs a 50% mean-pose baseline — a real but weak signal, not usable
product signal on this hardware.

## Non-negotiable rules (learned from the parent project's history)

The original `ruvnet/wifi-densepose` was audited and exposed as non-functional
(fake CSI parsing, hardcoded sensor reads, accuracy claims without any trained
weights — see `docs/JOURNAL.md` 2026-07-08). Therefore:

1. **No fabricated data on any production path.** Simulated/replayed data must
   be visibly tagged as such end-to-end, UI included.
2. **No accuracy number without its measurement protocol.** Every metric states
   dataset, split, and normalization next to the number.
3. **Every trained model must beat a dumb baseline** (mean predictor /
   majority class) on held-out data, or it is not shipped.
4. **Verify on real recordings/hardware before claiming anything works.**

## Architecture (3 layers, N-node from day one)

```
ESP32 nodes (parent firmware, ADR-018 UDP)      each node = 1 link AP→node
        │ UDP :5005
        ▼
L1  ingest + features   per (node, window): motion score, presence z-score,
        │               band powers. Node set is dynamic — keyed by node_id,
        │               nothing hardcodes node count.
        ▼
L2  detectors           v1: statistical (baseline calibration, thresholds)
        │               v2: small trained specialists (XY fingerprint from
        │               "I'm standing here" anchors, person count) — separate
        │               layer, same L1 features, honest eval per rule 3.
        ▼
L3  server + viz        WebSocket → browser: room map, per-node status,
                        live CSI terminal, capture controls, and only
                        validated sensing outputs. No fake position/person
                        marker is rendered before the model path passes eval.
```

Calibration flow (v1): record ~60 s of empty room → per-subcarrier baseline
(Welford mean/std). v2 adds guided anchors ("stand here") for fingerprinting —
concept borrowed from parent ADR-151, implementation our own.

Positioning rules and the data/model path live in
[docs/POSITIONING.md](docs/POSITIONING.md). In short: no browser-side person
marker, no "always one person" assumption, and no occupancy heatmap unless it
comes from a trained model evaluated on held-out captures.

## What we take from the parent repo (verified real)

- `firmware/esp32-csi-node/` — real `esp_wifi_set_csi_rx_cb` firmware, streams
  ADR-018 UDP frames. Flash it, don't rewrite it.
- ADR-018 wire format — documented in [docs/DATA-FORMAT.md](docs/DATA-FORMAT.md).
- `data/recordings/*.csi.jsonl` — 62 MB of real 2-node I/Q recordings.
  ⚠ Verified real RF, but they carry **no usable human-activity contrast**
  (JOURNAL 2026-07-08, experiment 02) — use for plumbing/replay/viz dev only,
  **never for evaluating detectors**.
- UI ideas/assets from `../ui/` (observatory, pointcloud viewer, through-wall).
- The ADR-151 calibration *concept* (baseline → anchors → small specialists).

Everything else (275k lines of Rust, 183 ADRs) stays behind.

## Layout

```
docs/JOURNAL.md      chronological work log: decisions, experiments, results
docs/DATA-FORMAT.md  wire + recording format reference
src/                 library code (python 3.12, numpy)
analysis/            numbered offline experiments; each writes its findings
                     into the JOURNAL
```

## Running

```bash
# own venv: numpy + aiohttp + torch (CPU); .venv/bin/python on POSIX,
# .venv/Scripts/python.exe on Windows
.venv/Scripts/python.exe analysis/01_presence_offline.py

# live LAN server for ESP bring-up
scripts/ruview-lite.sh start
scripts/ruview-lite.sh status
scripts/ruview-lite.sh tail
scripts/ruview-lite.sh stop
```

Dev data (not copied, referenced in place):
`../data/recordings/pretrain-1775182186.csi.jsonl` (2 min, label "mixed-activity", 2 nodes)
`../data/recordings/overnight-1775217646.csi.jsonl` (59 MB, overnight capture)

## 3x ESP bring-up checklist

1. Start the server with `scripts/ruview-lite.sh start`; it listens on HTTP
   `0.0.0.0:8099` and CSI UDP `0.0.0.0:5005`.
2. Flash/provision ESP nodes with unique `node_id` values and target the
   machine's LAN IP on UDP port `5005`.
3. Open the URL printed by the script, confirm all streaming nodes appear in
   the sidebar, then place those exact node ids on the map.
4. Click **Calibrate (60 s)** with the room empty. Presence output stays gated
   until this baseline exists.
5. Use **Record** to capture labeled sessions: `empty`, `walking`, `standing`,
   and later `anchor`. These JSONL files go to `data/captures/` and are ignored
   by git because they are local training/evaluation data.

## First single-person position trial

This is the current honest target: approximate position of one person, or
`empty` / `unknown`.

1. Record at least one `empty` session with nobody in the sensed area.
2. Select `anchor`, click **Pick anchor**, click the point on the map, stand
   there for 30-60 s, then **Record** / **Stop**.
3. Repeat anchors across the usable area. Keep AP and ESPs fixed.
4. Train:

```bash
scripts/ruview-lite.sh train
```

The server hot-loads `state/fingerprint-model.json`. The UI may show a person
marker only when `/api/state.position` is `single_person`; otherwise it shows
`empty`, `unknown`, or why the model is unavailable.

## Position model

The served model is a small PyTorch ensemble (design:
`docs/superpowers/specs/2026-07-08-csi-position-model-design.md`). Train it
from labeled captures:

```bash
scripts/ruview-lite.sh train
```

The trainer runs full leave-one-session-out evaluation against dumb baselines
(majority class, anchor centroid, and the kNN fingerprint from
`analysis/03_train_fingerprint.py`) and stores the report inside the
checkpoint. **The server refuses to serve a checkpoint that does not beat
those baselines** — until then `/api/state.position` reports `unavailable`
with the reason. Moving a node or AP marker on the map invalidates previously
recorded sessions (geometry hash mismatch); the UI warns when saving.
`debug`-labeled sessions never enter training.
