# Work journal

Chronological log of everything done in ruview-lite: decisions, experiments,
measured results, open questions. Append-only; newest entry last. Every entry
that reports a number must state how it was measured (README rule 2).

---

## 2026-07-08 — project start: audit context, first experiments, recordings verdict

### Why this project exists

Parent repo review (full session, Claude + Patryk) concluded:

- The original `ruvnet/wifi-densepose` (Python, 2025) was publicly audited as
  non-functional — fork `github.com/deletexiumu/wifi-densepose` documents fake
  CSI parsing, hardcoded sensor reads, and accuracy claims (94.2% pose, 96.5%
  fall detection) with **zero trained weights in the repo**. We verified the
  audit's claims against the local code: the hardcoded
  `CSI_DATA:1234567890,...` string still exists at
  `archive/v1/src/hardware/csi_extractor.py:614` (demoted to a "legacy" path),
  remediation comments ("must never silently return random data") confirm the
  history, and `find` turns up no weight files in v1.
- The current RuView repo is the post-audit rebuild: real firmware, real
  recordings, an honesty culture (retracted 92.9% PCK, metric-locked harness
  ADR-173). Its honest camera-supervised pose result is PCK@0.10 ≈ 59.5% vs a
  50% mean-pose baseline — real but weak; hence pose is out of scope here.
- Verified-real parts we reuse: ESP32 firmware (`esp_wifi_set_csi_rx_cb`,
  ADR-018 UDP), the recordings (see verdict below), UI assets, the ADR-151
  calibration concept.

### Decisions made today

- **Scope v1**: presence + disturbance heatmap + movement direction + live
  web viz (viz is part of v1, not an add-on — Patryk's explicit requirement).
  XY fingerprinting and person count are v2 (ML layer). Pose/skeleton: never.
- **N nodes is dynamic** (2..20+), nodes passively extract CSI from the home
  AP's traffic. Streams keyed by `node_id`; nothing hardcodes the count.
- **Models are a separate layer** (L2): v1 detectors are statistical
  (baseline + thresholds, no training); trained specialists plug in later
  behind the same feature interface (L1).
- Python 3.12 + numpy for v1 (parent repo's `.venv`); revisit only if live
  ingest can't keep up (it will — this is ~kB/s per node).
- Docs in English, discussion in Polish.

### Built today

- `src/csi.py` — ADR-018 UDP frame parser + `.csi.jsonl` recording loader
  (streams keyed by `(node_id, n_sc)`).
- `src/baseline.py` — Welford per-subcarrier baseline, gain normalization,
  informative-subcarrier mask, windowed `motion_score` / `presence_z`.
- `analysis/01_presence_offline.py` — experiment 01 (protocol in file header).
- `analysis/02_recording_diagnostics.py` — experiment 02 (see below).

### Experiment 01 — presence separation on parent recordings: NEGATIVE

Protocol: baseline = first 10 min of `overnight-1775217646`; negatives = rest
of overnight; positives = `pretrain-1775182186` (labeled "mixed-activity");
1 s windows, per-stream. Result: **no separation whatsoever** — e.g. node 1
(64 SC): motion P50 0.98 (night) vs 0.99 (activity); share of activity windows
above the night P95 threshold: 0.0%.

### Experiment 02 — diagnostics: the recordings, not the method

1. **Feature variants** (gain-normalized std / dB std / frame-to-frame
   correlation): none separate; "mixed-activity" scores *slightly lower* than
   overnight.
2. **Authenticity**: 100% unique frames, healthy dynamics (amp up to 128,
   mean |Δamp| 2–6), plausible LLTF nulls → the recordings are **real RF**,
   not synthetic/replay.
3. **Transmitter mixture**: consecutive-frame correlation histogram is
   multimodal (main mode 0.6–0.8, second at 0.9–1.0) → the capture was
   promiscuous, mixing several transmitters. ADR-018 carries **no TX MAC**,
   so the sources cannot be separated exactly; greedy spectral-shape
   clustering (stand-in) finds 4–5 clusters in overnight, and per-cluster
   motion is *still* flat across recordings.
4. **Firmware's own numbers**: `vitals` lines (on-device processing, saw every
   frame) show motion_energy P50 4.84 (overnight) vs 6.22 ("mixed-activity")
   — hugely overlapping distributions. Also `n_persons: 4` and
   `heartrate_bpm: 85` on this data — firmware edge outputs are not credible.

**Verdict: the parent repo's recordings carry no usable human-activity
contrast and cannot validate any detector.** Either both captured similar
conditions (the "mixed-activity" label is aspirational — nothing in the file
proves a person was near the links) or the setup drowned the signal: RSSI in
vitals lines is −19…−21 dBm, i.e. nodes ~1 m from the transmitter, where the
direct path dominates and a human perturbation is relatively tiny. Consistent
with the parent project's pattern: data published without a sanity check.
They remain useful as **plumbing/replay data only** (parser dev, viz dev,
load testing) — never for evaluation.

Recording defects found on the way (each becomes a v1 requirement):
- `rssi` field in `raw_csi` lines is a constant `1` (recorder read the wrong
  byte); vitals lines have correct RSSI.
- "overnight" actually spans ~52 minutes (~133k frames), not a night.
- `subcarriers` conflates ESP-IDF CSI buffer sections: 64/128/192 entries =
  LLTF / +HT-LTF / +STBC-HT-LTF, not just HT20/HT40 — must be decoded, not
  divided.
- No TX MAC, no channel/frequency stored, no ground-truth activity labels.

### Requirements for OUR capture pipeline (derived from the above)

1. **TX MAC in every frame** — either extend the wire format or filter to the
   AP's MAC on-device. Without it, per-link analysis is impossible.
2. Store channel/frequency, bandwidth, and CSI section layout explicitly.
3. Correct RSSI per frame (wire offset 16, i8).
4. **Labels at capture time**: the recording tool prompts/logs actual activity
   ("empty room" / "walking" / "standing at X") — no post-hoc labels.
5. Node placement: NOT next to the AP; links must cross the sensed space.

### Open questions / next steps

- [x] Live ingest server + WebSocket + first viz → done same day, see next entry.
- [ ] Capture tool with at-capture labeling (v1 requirement 4).
- [ ] When Patryk's 3× ESP32 arrive: flash patched firmware, verify v2
      stream, record first *labeled* dataset (5 min empty / 2 min walking /
      2 min standing still), rerun experiment 01 on it. **This is the first
      moment any detector claim can be made.**
- [x] Firmware TX MAC → v2 frame patch written, see next entry.
- [ ] Check with 1 node + phone as traffic generator whether pinging the AP
      raises frame rate enough (~10 Hz beacons may suffice for presence but
      direction needs more).

---

## 2026-07-08 (later) — calibration design, live server + viz, firmware v2 frame

### Calibration design (Patryk's question: "rysujemy mapkę?")

Decided and written up in `docs/CALIBRATION.md`. Summary: **yes, map first**,
but with honest layering — the floor plan (walls, meters, AP + node placement)
serves rendering/zones/fingerprinting; the RF detectors need only the
empty-room baseline (60 s, Welford, quality gates). Anchors ("tu stoję") are
phase 2 and feed the ML fingerprint. Walls are presentation, NOT RF modeling.
Key coupling: anchors are tied to the baseline version they were recorded
under; moving furniture invalidates both; moving a node marker on the map
prompts recalibration.

### Built: live server + first visualization (v1 skeleton)

- `src/pipeline.py` — online counterpart of experiment 01: per-stream ring
  buffers, calibration job with quality gates (streams under 3 Hz skipped,
  with warnings surfaced to the UI), windowed motion/presence-z, per-node
  disturbance, presence hysteresis. **Thresholds are provisional** (marked in
  code) — cannot be validated until the first labeled recording exists.
- `src/server.py` — aiohttp: static UI, `/api/state`, `/api/room` (floor plan
  CRUD), `/api/calibrate`, `/ws` at 5 Hz; ingest from live UDP :5005 (v1+v2
  frames) or `--replay <file> [--speed N]`.
- `ui/index.html` — single-file vanilla-JS dark dashboard (dataviz reference
  palette): floor-plan editor (walls/AP/nodes, 0.5 m grid, drag to move,
  erase), per-link disturbance heatmap (additive blue ellipses AP→node),
  pulsing node markers, per-node cards with sparklines, badges
  LIVE/REPLAY/NO-DATA + UNCALIBRATED/CALIBRATING%/CALIBRATED, presence pill
  (only lights up when calibrated — README rule 1). Screenshot:
  `docs/img/ui-replay.png`.
- Own venv (`.venv`, python 3.14: numpy + aiohttp — the only dependencies).

Verified end-to-end on replay (overnight recording, 8×): calibration runs,
warnings surface, features flow, UI renders; REPLAY badge visible.
Run: `.venv/bin/python src/server.py --replay ../data/recordings/overnight-1775217646.csi.jsonl --speed 8`
then open http://127.0.0.1:8099/.

### Built: firmware raw-CSI v2 frame (TX MAC + channel)

Patch applied to the parent firmware tree (`csi_collector.[ch]`) and exported
as `firmware/csi-frame-v2.patch`. Magic `0xC5110008` (0xC5110004 was TAKEN by
fused vitals — the firmware has a magic registry in `rv_feature_state.h`;
bytes 18–19 were also already claimed by optional ADR-110 HE tagging, so the
v2 extension uses byte 19 bit 5 + bytes 20–27). Layout in `DATA-FORMAT.md`.
Host parser handles v1+v2 (`src/csi.py`), byte-level round-trip tested
(`tests/test_csi.py`, 3/3 OK). **Not compiled** — no ESP-IDF here; compile +
hardware-verify when the ESPs arrive. Fallback if the patch misbehaves:
provision nodes with `--filter-mac <AP MAC>` (ADR-060 path, already in the
parent firmware + provision.py) and keep v1 frames.

### Open questions / next steps (carried + new)

- [ ] Labeled-capture tool (extend `src/server.py` with a /api/record
      endpoint + activity label prompts, write our own .jsonl with tx_mac,
      channel, correct RSSI).
- [ ] Direction-of-movement feature (link light-up ordering) — needs ≥3 nodes
      and real data.
- [ ] Validate provisional thresholds (DISTURB_ON/OFF etc.) on first labeled
      recording; promote experiment 01 to the standard eval harness.
- [ ] ESPs arrive: compile patched firmware (or fallback --filter-mac), flash,
      place per CALIBRATION.md guidance, first labeled dataset, first honest
      detector numbers.
- [ ] Auth: server now binds 0.0.0.0 (Patryk views it from another LAN device)
      with no auth. Fine for replay data; add at least a shared token before
      live home-presence data flows (presence-at-home is sensitive).

---

## 2026-07-08 (evening) — viz v2 (infinite grid, heat field, 2D/3D), position decision, ESPectre intake

### Decisions

- **Position = ML fingerprinting, no geometric estimator.** Patryk explicitly
  rejected the "line-crossing sensor" intermediate step; noted in
  CALIBRATION.md. The fingerprint path needs: labeled anchors (phase 2 UI),
  per-link feature vectors (subcarrier-resolved, not just scalar disturbance),
  and honest leave-one-anchor-out eval. No position is shown until then.
- **Map canvas is infinite** (pan = drag, zoom = wheel, adaptive grid) — the
  room width/height bounding box is gone; Patryk draws the whole house.
  Heat-field bounds now follow the geometry bbox (walls/AP/nodes + margin).
- **Heat rendering uses a fixed absolute scale** (FIELD_SCALE=2.0). Auto-gain
  was implemented and rejected: it normalized the current max to white-hot, so
  a quiet room looked ablaze. Also fixed a real bug: decay+accumulate without
  scaling the deposit by (1-DECAY) amplified steady-state ~7×.
- 2D/3D toggle: three.js r128 + OrbitControls from CDN (same set as parent
  demos). One shared heat field texture drives both views. Screenshots:
  `docs/img/ui-2d.png`, `docs/img/ui-3d.png`.

### ESPectre intake (github.com/francescopace/espectre)

Reviewed per Patryk's link. It is **binary motion detection only**
(IDLE/MOTION + movement score; explicitly no localization) — confirms nobody
gets position for free from one ESP32; our anchor+ML plan stands. Worth
stealing for our L1 (backlog):
- **NBVI subcarrier selection** — 12 non-consecutive subcarriers picked by
  stability metrics (they claim F1>96% with zero manual config, unverified);
  our informative-SC mask is cruder.
- **Hampel filter** on features (outlier removal), gain-lock stabilization.
- Placement guidance: 3–8 m from the router — matches our "not next to the
  AP" lesson from the parent recordings.
- Notably ESPectre supports plain ESP32 and C3 — the parent repo's "not
  supported" table (single-core DSP argument) doesn't apply to our
  architecture either, since our nodes just stream and the host does DSP.

### Also

- Default room set to Patryk's 7×2 m corridor (state/room.json; he'll redraw).
- Multi-client note: Patryk edits the map from his browser while agents PUT
  room.json — last write wins, no merge. Acceptable for now (single user).
- Playwright-based UI verification: Patryk asked to stop spending tokens on
  screenshots — he checks the UI himself from his machine. Do quick API-level
  checks (curl) only.

### Design fix (Patryk's catch): map nodes must be bound to reality

Original node tool let you place any number of markers with invented ids,
disconnected from what's actually streaming — Patryk hit it immediately
(streaming nodes 1&2 in the sidebar, nothing placeable-sensible on the map).
Fixed: the Node tool now offers a dropdown of **only the currently-streaming
node ids that are not yet placed** (id + rate), plus a "planned" option that
creates a dashed ghost marker (placement planning for future ESPs — ghosts
never render heat or pretend to carry data). Cards for streaming nodes
missing from the map show "NOT ON MAP → Edit map → Node". Node identity =
the ADR-018 `node_id` byte (from NVS provisioning); when v2 frames flow,
the picker can also show MAC/channel.

Lesson recorded: bind every UI affordance to the data that actually exists —
the same rule the project applies to detection output (rule 1) applies to
configuration surfaces.

### Status freeze: waiting for hardware

The replay data shows almost nothing on the heatmap **because the recordings
contain no activity contrast** (experiment 01/02) — with the honest fixed
scale, that renders as near-darkness, correctly. A simulated-walker demo mode
was proposed and **rejected by Patryk ("Dobra jebać. Czekamy na ESP") — do
not build a simulator.** Next milestone requires real hardware: flash
firmware (v2 patch or --filter-mac fallback), place nodes per CALIBRATION.md,
first labeled recording, threshold validation, then the anchor UI for the ML
position path.

---

## 2026-07-08 (night) — repo intake for rewrite decision

Patryk asked whether `ruview-lite` is the place to rewrite the parent project
into something that actually works. Reviewed README/AGENTS/CALIBRATION,
current source, UI, tests, and state files.

Findings:
- This repo is already the right shape for the rewrite: small Python ingest +
  baseline + aiohttp/WebSocket + honest 2D/3D heat visualization. It is about
  2.1k lines total including docs/UI, versus the parent repo's unauditable
  Rust/ADR sprawl.
- Existing tests pass: `.venv/bin/python tests/test_csi.py` validates v1/v2
  frame parsing; `py_compile` over `src/*.py` and `analysis/*.py` also passes.
- The current product boundary is honest: presence/disturbance only after
  calibration, replay visibly tagged, heatmap labeled as link disturbance and
  not position.
- The missing product layer is still the important one: labeled capture,
  anchor recording, feature-vector persistence, and the first ML fingerprint
  model for position/shape-ish blob output.

Decision: continue here. Keep the parent repo only as firmware/raw-material
source and stop investing in its sensing algorithms.

---

## 2026-07-08 (night) — 3x ESP bring-up path

Patryk asked to continue toward a setup where three ESP nodes can be plugged
in, calibrated, and observed live.

Built:
- `scripts/ruview-lite.sh` starts/stops/statuses/logs the whole lite server,
  binding HTTP to `0.0.0.0:8099` and live CSI UDP to `0.0.0.0:5005` by
  default. It prints the LAN URL for browser testing.
- `src/server.py` now has capture-session endpoints:
  `/api/recording`, `/api/recording/start`, `/api/recording/stop`.
  A capture label belongs to the session (`empty`, `walking`, `standing`,
  `anchor`), and every live UDP CSI frame received during that session is
  written to `data/captures/*.jsonl` with timestamp, label, node id, RSSI,
  subcarrier count, I/Q payload, and v2 TX MAC/channel fields when present.
- `ui/index.html` exposes a small Record/Stop control and live frame count in
  the header. This is deliberately capture-only; no model claim is attached.
- `src/pipeline.py` now refuses to reuse a replay baseline while running in
  live mode; the UI stays UNCALIBRATED until a real empty-room calibration is
  recorded from the current source.
- README now has a 3x ESP bring-up checklist.

Next:
- Flash/provision the three ESPs, verify all node ids show as streaming, place
  them on the map, run empty-room calibration, then record the first labeled
  sessions. Anchor point picking on the map is the next UI step once live
  packet flow is verified.

---

## 2026-07-08 (night) — first model scaffold

Patryk asked about the model for reading/processing captured data.

Built:
- `src/fingerprint.py` reads ruview-lite capture JSONL sessions, groups CSI
  into 2 s windows, extracts fixed-width per-node/per-subcarrier-count feature
  vectors (binned normalized amplitude mean/std, motion, RSSI stats), and
  provides a small kNN fingerprint model.
- `analysis/03_train_fingerprint.py` trains/evaluates the model offline. It
  reports leave-one-session-out presence accuracy against majority-class
  baseline and anchor-position error against centroid baseline. This preserves
  the rule: no live model claim unless it beats dumb baselines on held-out real
  captures.
- `tests/test_fingerprint.py` is a format/pipeline tripwire. It uses a tiny
  synthetic fixture only to verify parsing/vectorization/model round-trip, not
  to claim sensing quality.

Decision: the model is not wired into live UI yet. First collect real
`empty`/`walking`/`standing`/`anchor` captures from the 3 ESP setup, then run
experiment 03. Live inference comes only after the held-out report is better
than baseline.

---

## 2026-07-08 (night) — low-rate passive CSI calibration

First 3-node bring-up showed passive CSI arrives in bursts and often below
the original 3 Hz calibration gate. Patryk asked if 3 Hz is necessary.

Decision: no — it was a conservative quality gate, not a physics requirement.
For this bring-up we changed `src/pipeline.py` to low-rate mode:
- feature window: 1 s → 5 s,
- rate display/history: 3 s → 10 s,
- stale timeout: 5 s → 12 s,
- calibration gate: 3 Hz → at least 30 frames and 0.5 Hz.

Trade-off: lower frame-rate streams can now calibrate and produce features,
but output reacts slower and noisier. If we later generate controlled WiFi
traffic and get stable higher-rate CSI, tighten these gates again.

---

## 2026-07-08 (night) — live frame terminal

Patryk asked for a small terminal at the bottom of the dashboard showing all
live data the ESPs transmit. Added a metadata-only frame monitor:
- `src/server.py` keeps a 200-frame ring buffer with timestamp, sequence,
  node id, RSSI, subcarrier count, UDP datagram size, magic, source IP/port,
  and v2 TX MAC/channel fields when present.
- `/api/frames` exposes the same ring buffer; `/api/state` includes it so the
  existing WebSocket can update the UI without a second connection.
- `ui/index.html` now has a bottom "Live frames" terminal showing the latest
  frame metadata. It intentionally does not dump full I/Q arrays into the UI.

Verified after restart: all three nodes emit parseable v1 CSI frames into the
terminal (`0xC5110001`, 64 subcarriers, 148-byte datagrams).

### Follow-up: terminal must show CSI, not just RSSI

Patryk correctly pointed out that a terminal dominated by RSSI is misleading
because the system is supposed to be CSI-based. Updated the frame monitor and
UI:
- backend now computes per-frame CSI amplitude mean/std/min/max, mean absolute
  amplitude delta versus previous frame from the same node, phase std, and a
  16-bin subcarrier amplitude profile;
- bottom terminal now renders those CSI fields first and shows RSSI only as an
  auxiliary radio field.

### Follow-up: heatmap blank after calibration

Patryk expected visible heat once ESPs streamed. The old heat field used only
`node.disturbance`, which is a calibrated detector output:
`max(0, motion-1) + max(0, presz-1)`. After a fresh baseline, quiet-but-live
CSI can have `motion < 1` and `presz < 1`, so the honest detector says zero
and the map stays dark even though frames are arriving.

Changed the map to render **CSI link activity preview**: per-node live
`amp_delta/amp_std` activity from the frame monitor is blended into the heat
field at low gain, while calibrated `disturbance` still drives presence logic.
The caption now says "CSI link activity (not position)".

### Correction: map should estimate person position, not show AP→node cables

Patryk correctly rejected the link-activity visualization as the wrong product
surface. Updated `ui/index.html` again:
- removed AP→node animated link lines from the 2D and 3D normal views;
- changed the heat field into an untrained person-likelihood grid;
- each grid cell is scored from current CSI activity across all AP→node links,
  with multi-link agreement weighted much higher than single-link activity;
- the map now renders a blob plus an `est x,y` centroid marker.

This is still a geometric/CSI heuristic, not the final anchor-trained
fingerprint model. The next real position step remains anchor captures +
`analysis/03_train_fingerprint.py`.

### Correction: disable the untrained person-position heuristic

Patryk correctly rejected the "person-likelihood grid" above. It assumed the
room contains a person, effectively assumed one person, and placed a marker
from AP-to-node activity geometry without any trained calibration model or
held-out validation. That violates the project rules just as much as a fake
demo would.

Changed:
- removed the UI code path that can render an `est x,y` person marker without
  a model output;
- the heat-field layer is now only a reserved rendering target for a future
  trained/validated occupancy model;
- README feasibility wording was tightened: CSI features and baseline are
  available, but XY/person blobs are not shipped until labeled captures prove
  they beat dumb baselines.

Next real position path: collect labeled `empty` and anchor captures from the
3-ESP setup, train/evaluate an occupancy/fingerprint model offline, then wire
only that model output into the map.

### Positioning research note

Checked the practical direction against ESP-CSI docs and common Wi-Fi sensing
approaches (CSI fingerprinting, SpotFi-style AoA/ToF, and radio tomographic
imaging). Added `docs/POSITIONING.md`.

Decision:
- current 3x ESP32-S3 SISO receivers can provide CSI amplitude/phase features,
  but not a direct body-shape/image measurement;
- SpotFi-like AoA/ToF is not the first path because it depends on antenna-array
  phase structure / multi-antenna CSI;
- RTI-style "shape" needs many crossing links and an inverse solver; three
  AP-to-node links are too sparse;
- the workable first path is supervised fingerprinting / occupancy-grid
  modeling from labeled anchors in this room, with explicit `empty` and
  `unknown` outcomes and no assumption that a person is always present.

Product rule added: the browser renders only backend model outputs
(`occupancy_grid`, `persons`, confidence, unknown reason). It must not recreate
inference heuristics in JavaScript.

---

## 2026-07-08 (night) — first honest single-person position trial path

Patryk clarified the target: no body shape, no multi-person yet; the practical
v1 goal is approximate position of one person, or `empty` / `unknown`.

Built:
- UI anchor workflow: select `anchor`, click **Pick anchor**, click the map,
  then record. The selected map coordinate is written into the capture session
  and every `raw_csi` frame as `anchor: {"x": ..., "y": ...}`.
- `analysis/03_train_fingerprint.py` now uses 5 s windows by default (current
  passive ESP streams are low-rate/bursty) and writes model metadata including
  window size, bins, labels, sessions, rows, and `supports_max_people: 1`.
- `scripts/ruview-lite.sh train` trains from `data/captures/*.jsonl` into
  `state/fingerprint-model.json`.
- The live server hot-loads that model and adds `/api/state.position`.
  It refuses live position inference unless the model has both `empty` captures
  and anchor captures. This prevents the "always occupied / always one person"
  failure mode.
- The browser renders only backend model output: a single marker appears only
  when `position.state == "single_person"`. Otherwise it shows `empty`,
  `unknown`, or the unavailable reason.

Verification:
- `.venv/bin/python tests/test_csi.py`
- `.venv/bin/python tests/test_fingerprint.py`
- `.venv/bin/python -m py_compile src/*.py analysis/*.py tests/*.py`

Live status after restart: server on `http://10.1.11.4:8099/`; position state
correctly reports unavailable until a trained model exists. ESP packet flow is
still bursty; after restart node 1 was active and nodes 2/3 had stale periods,
so the first dataset should be recorded only when all three nodes are receiving
frames reliably or after adding a traffic generator.

---

## 2026-07-08 — migration to Windows host, code review, neural model design

### Migration (Patryk moved the project to a Windows machine)

- Deleted the Linux `.venv`, recreated on Windows (Python 3.13.5, numpy 2.5.1,
  aiohttp 3.14.1). All tests pass (`test_csi.py` 3/3, `test_fingerprint.py`).
- `scripts/ruview-lite.sh` fixed for Git Bash on Windows: venv interpreter
  under `Scripts/`, LAN IP via `Find-NetRoute`, start without `setsid`.
- Server verified live on `http://10.0.8.4:8099/`, UDP ingest path verified
  with one synthetic v1 frame (plumbing only, server restarted afterwards).
  ESPs still target the old Linux host IP — must be re-provisioned to
  `10.0.8.4:5005`. Patryk expects better packet rate at this location.

### Code review findings (full pass over src/analysis/tests/UI)

- **Rule-3 gap**: `analysis/03_train_fingerprint.py` writes the model
  regardless of eval outcome and `server.py` serves it if it merely has
  empty+anchor labels. Measured on the existing 5 captures: presence kNN
  82.4% = majority 82.4%; position kNN 3.48 m ≈ centroid 3.49 m — the model
  ties the dumb baselines and is being served anyway. Fix folded into the
  new model design (serving gate).
- `debug`-labeled session trains as presence-positive (`label_is_presence`).
- Train/inference skew: live inference feeds `st.last_rssi` to every frame in
  the window, so live `rssi_std` is always ~0 while training uses real
  per-frame values (`server.py` PositionModelRunner).
- Stale docstring: `csi.py` says v2 magic 0xC5110004; the constant is
  0xC5110008.

### Neural position model — designed and approved

Full spec: `docs/superpowers/specs/2026-07-08-csi-position-model-design.md`.
Decisions (Patryk): position-XY is the primary target (empty/unknown/xy+σ);
continuous data accumulation with retraining built into the product; PyTorch
train+infer on the server (nothing deployed to ESPs); **quality beats training
time** — full LOSO eval and a 5-member ensemble. Per-node shared CNN encoder
(2×64×64 windows) + node-id embeddings + attention pooling + presence/position
heads. Geometry hash versioning invalidates captures when node/AP markers
move. README rule 3 becomes code: the server refuses any checkpoint (kNN
included) whose stored eval does not beat majority/centroid/kNN baselines.

---

## 2026-07-08 (Windows, night) — neural position model implemented; rule 3 gate proven live

Implemented the full spec (`docs/superpowers/specs/2026-07-08-csi-position-
model-design.md`) on branch `csi-position-model`, 13 plan tasks, all tests
green (`tests/test_windows.py`, `test_model.py`, `test_train_net.py`,
`test_recorder.py`, `test_position_runner.py`, `test_pipeline_rssi.py`, plus
the pre-existing suites):

- `src/windows.py` — shared window builder (4 s, 64×64 time×subcarrier,
  amp + baseline-z channels) used by BOTH training and live serving (no
  train/serve skew); trainable-label policy (`debug` excluded), geometry
  hash (0.1 m rounding), baseline loading.
- `src/model.py` — CsiNet (shared per-node CNN encoder + node-id embedding +
  attention pooling + presence/position heads with log-σ), masked multi-task
  loss, CSI augmentations (node dropout etc.), 5-member ensemble training,
  checkpoint I/O, embedding OOD detector, `beats_baselines()` gate.
- `analysis/04_train_net.py` — experiment 04: full LOSO vs majority/centroid/
  kNN, report stored inside the checkpoint; `ruview-lite.sh train` now runs it.
- `src/server.py` — `NeuralPositionRunner` replaces the ungated kNN serving;
  refuses checkpoints that fail the gate or whose geometry hash mismatches
  the current room; captures now record geometry+baseline hashes; PUT
  /api/room reports how many sessions a geometry change invalidates (UI warns).
- Fixes from review: per-frame RSSI in the live pipeline (train/serve skew),
  v2 magic docstring.

### Experiment 04 first run — on the OLD (pre-move) captures: gate held

Protocol: LOSO by session; 51 windows from 4 sessions (1× empty, 3× anchor;
debug excluded automatically); presence = all windows, position = anchor
windows; 5-member ensembles per fold.
Result: presence net 100% = majority 100% (each fold trivially separable —
no information in the comparison); position net median 9.26 m vs centroid
4.35 m vs kNN 3.36 m — the net, never having seen the held-out anchor's
location, extrapolates badly with only 2 training anchors per fold.
**`beats_baselines: false` → the server refused to serve the checkpoint.**
This is the failure mode the gate exists for, observed working end-to-end.

Patryk then declared the old captures stale (pre-move conditions) — deleted
`data/captures/*` and both old model artifacts. Baseline.json kept for now
but **recalibrate before the next recording session**. Next: record a fresh
labeled dataset at the new location (15–25 anchors, ≥3 empty, walking).

---

## 2026-07-08 — mobile training-data UI and stale dataset cleanup

Patryk asked to make the web UI more mobile-friendly, remove obsolete local
training data, and add GUI controls for deleting captures and retraining.

Changed:
- Added server-side capture management:
  - `GET /api/captures` returns a provenance-aware manifest with label, frame
    count, geometry compatibility, anchor coordinate status, and trainability.
  - `DELETE /api/captures/{name}` deletes only a basename under
    `data/captures/` and refuses path traversal or the active recording.
  - `GET /api/train` / `POST /api/train` expose a single background training
    job that runs the existing `analysis/04_train_net.py` path. The model
    serving gate is unchanged: checkpoints still must beat dumb baselines on
    held-out sessions before the server will use them.
- Added a `Data` panel to `ui/index.html` with capture listing, per-capture
  delete buttons, a train button, training status badge, and trainer log.
- Added responsive CSS for phone-sized screens: the map/cards/terminal stack
  vertically, the header scrolls internally instead of forcing page overflow,
  and the training-data panel becomes a bottom sheet.
- Deleted obsolete local training artifacts:
  - 5 files from `data/captures/*.jsonl`
  - `state/fingerprint-model.json`
  - `state/position-net.pt`
  Kept `state/room.json` and `state/baseline.json`.

Verification:
- `.venv/Scripts/python.exe tests/test_data_management.py`
- `.venv/Scripts/python.exe tests/test_position_runner.py`
- `.venv/Scripts/python.exe tests/test_train_net.py`
- `.venv/Scripts/python.exe -m py_compile src/server.py analysis/04_train_net.py tests/test_data_management.py`
- full test sweep: every `tests/test_*.py` passed.
- `node` syntax check for the embedded `ui/index.html` script passed.
- Browser check on `http://127.0.0.1:8099/`:
  - desktop: no page-level horizontal overflow, `Data` panel opens, empty
    dataset shows `0/0 usable`, train button disabled.
  - mobile viewport 390x844: layout switches to column, no page-level
    horizontal overflow, `Data` panel opens as a bottom sheet.

Open questions / notes:
- UDP port `5005` was already owned by another Windows process during
  verification, so the local check used UDP `5015` while serving HTTP on
  `127.0.0.1:8099`. Do not assume ESP traffic was connected during this UI
  verification.

---

## 2026-07-08 — live bring-up at the new location: 34 Hz, mixed CSI buffer widths

After re-provisioning, node 1 streams to the Windows host at **34 Hz**
(RSSI −45…−64, src 192.168.0.128) — versus the bursty <3 Hz at the old
location. Patryk's "the environment was terrible" diagnosis confirmed; no
traffic generator needed so far.

The live stream interleaves 64-, 190- and 192-entry CSI frames (ESP-IDF
buffer sections, as experiment 02 predicted). Fixed the model input path:
`windows.build_node_image` now slices the **LLTF section [0:64]** from any
wider buffer (the earlier pair-averaging assumption was wrong — 128/192 are
appended sections, not HT40 bins); frames narrower than 64 are rejected and
sub-64-SC streams are skipped in window building. Full test sweep green.

Reminder before recording the first dataset here: **recalibrate the
empty-room baseline** (the kept baseline.json is from the old setup) and
place/verify all three nodes.
