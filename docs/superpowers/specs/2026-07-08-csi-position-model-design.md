# CSI position model — design

Date: 2026-07-08. Status: approved by Patryk (this doc is the written form of
that conversation). Scope: the first trained neural model for ruview-lite —
single-person position, or `empty` / `unknown`.

**Governing principle (Patryk's explicit call): quality beats training time.**
Whenever a design choice trades accuracy/honesty against compute or wall-clock
training time, pick accuracy. Training runs on the server CPU and nobody is
waiting on it.

## Goals and non-goals

Goal: given a 4 s multi-node CSI window, output one of:

- `empty` — model is confident nobody is in the sensed area,
- `single_person` with `(x, y)` in meters, predicted uncertainty `sigma_m`,
  and confidence,
- `unknown` with a reason (low presence confidence, high position uncertainty,
  or out-of-distribution input),
- `unavailable` with a reason (no model, model does not beat baselines, no
  calibration, not enough frames).

Non-goals for this model: direction of movement, person counting, pose. The
architecture leaves room for extra heads later but no labels are collected for
them now.

Inference runs **on the server** (PyTorch, CPU). ESP32 nodes only stream CSI;
nothing is deployed to the ESPs.

## Supervision — where labels come from

- `anchor` sessions (existing UI workflow: pick a map point, stand there,
  record): presence = occupied, position label = the anchor `(x, y)`.
- `empty` sessions: presence = empty, position head masked out.
- `walking` sessions: presence = occupied, position head masked out (no
  per-second ground truth exists).

Node and AP coordinates are **not** model inputs — fingerprinting learns the
CSI→position mapping directly and node placement is baked into the training
data. The learned per-`node_id` embedding stands in for "which link is this".
Geometry instead acts as a **validity key** (below).

## Input representation

Window: 4 s, cut every 1 s in training (overlap is fine because evaluation
splits by session, never by window). Per stream `(node_id, n_sc)`:

- Require ≥ 8 frames in the window, else the node is excluded from fusion for
  that window (and reported).
- Resample frames to a fixed 64-step time grid by per-subcarrier linear
  interpolation (robust to uneven arrival times).
- 128-subcarrier (HT40) streams are pair-averaged down to 64.
- Channels, each `[64 time × 64 subcarrier]` float32:
  1. gain-normalized amplitude (frame ÷ frame mean) — the absolute spatial
     fingerprint;
  2. z-score against the empty-room baseline active when the data was
     captured, clipped to ±6 — deviation-from-empty. If no baseline: zeros
     plus a flag.
- Per-node scalar vector `[4]`: window coverage (frames / expected), mean
  RSSI (normalized), RSSI std, baseline-available flag.

Model input is a dict `node_id → (image [2,64,64], scalars [4])`. The node set
is dynamic (2..20+); nothing hardcodes a count.

## Architecture (~150k parameters per ensemble member)

- **Per-node encoder, shared weights**: Conv(2→16) → Conv(16→32) →
  Conv(32→64) (3×3 kernels, BN, ReLU, 2×2 max-pool after each) → global
  average pool → 64-d; concat scalars [4] and a learned 16-d `node_id`
  embedding → linear → 96-d node token.
- **Fusion**: attention pooling — one learned query attends over node tokens,
  masked for absent nodes → 96-d room embedding.
- **Heads**:
  - presence: linear 96→2 (empty / occupied);
  - position: linear 96→3 = `(x, y, log σ)`, coordinates normalized to the
    geometry bounding box.
- **Ensemble**: 5 members, identical architecture, different seeds (quality
  over training time). Prediction = mean over members; uncertainty combines
  each member's predicted σ with the inter-member spread of (x, y).

Unknown `node_id` at inference (not in the checkpoint's registry): the node is
excluded from fusion and surfaced in the API; it joins the model at the next
retrain.

## Training

- Loss: cross-entropy (presence) + Gaussian NLL on `(x, y, σ)` masked to
  anchor windows only. Class-balanced sampling for empty vs occupied.
- AdamW, lr 1e-3 cosine schedule, batch 64, up to 200 epochs with early stop
  on fold-validation loss. Train as long as it keeps improving.
- Augmentations: random window offset within session, subcarrier dropout
  (10%), amplitude jitter ±10%, whole-node dropout p=0.15 (robustness to a
  dead ESP), Gaussian noise on channel 1.

## Dataset validity — geometry and baseline versioning

- `geometry_hash` = hash of node + AP coordinates rounded to 0.1 m (below
  the sensing resolution; jitter from map dragging must not fork the
  dataset), computed from the
  `room` snapshot that `capture_start` already writes into every session.
  Training uses only sessions whose hash matches the current room. Moving a
  node/AP marker in the UI warns: "this invalidates N training sessions".
- The active baseline's hash is additionally written into `capture_start`
  (new field), because input channel 2 must be computed against the baseline
  that was in force at capture time.
- Minimum viable first dataset: 15–25 anchors × 60 s, ≥ 3 empty sessions at
  different times of day, 2–3 walking sessions. Continuous accumulation after
  that: record more sessions, re-run training, model grows with the data.

## Evaluation — README rule 3 enforced in code

- Protocol: full **leave-one-session-out** (retrain per fold — quality over
  training time). Report:
  - presence: accuracy and F1 vs (a) majority-class baseline, (b) the
    existing kNN (`src/fingerprint.py`), which is retained as the mandated
    dumb baseline;
  - position: median and mean Euclidean error in meters on anchor windows vs
    (a) centroid-of-training-anchors, (b) kNN.
- The full evaluation report is written into the checkpoint metadata.
- **The server refuses to serve any checkpoint whose metadata does not show
  it beating the baselines** (presence beats majority AND position error
  below both centroid and kNN). It reports
  `unavailable: model does not beat baselines yet — collect more data`.
  The same gate applies to the kNN model (currently served ungated; as of
  2026-07-08 it ties the baselines: 82.4% vs 82.4%, 3.48 m vs 3.49 m — so it
  must stop being served until something beats them).
- Live `unknown` policy: P(occupied) < 0.7 → unknown; combined σ > 1.5 m →
  unknown; room-embedding distance to the training set above its P95 →
  unknown (out-of-distribution: two people, a pet, moved furniture). Always
  with a machine-readable reason.

## Serving

- Checkpoint (ensemble state_dicts + node registry + normalization constants
  + eval report) in `state/`, hot-reloaded on mtime change, same pattern as
  the current model runner.
- Inference every state tick on the last 4 s window; CPU, milliseconds even
  ×5 members.
- API: `/api/state.position` keeps
  `state ∈ {empty, single_person, unknown, unavailable}`; `person` gains
  `sigma_m`. UI contract unchanged: a marker renders only on
  `single_person`.
- New dependency: `torch` (CPU build).

## Components

- `src/model.py` — window dataset from `data/captures/*.jsonl`, network,
  training loop, LOSO evaluation harness, checkpoint I/O.
- `analysis/04_train_net.py` — training/eval CLI, wired into
  `scripts/ruview-lite.sh train`.
- `src/server.py` — checkpoint runner with the beats-baselines gate
  (replacing ungated kNN serving).
- Tests: tripwire on synthetic fixtures only (shapes, masked loss, save/load
  round-trip, gate logic) — plumbing verification, never a quality claim.

## Risks / open questions

- Neural net vs kNN crossover: below ~1 h of captures the net may lose to
  kNN; the gate handles this honestly (nothing is served until something
  wins).
- Anchor-only position supervision means the model interpolates between
  standing positions; accuracy for a *moving* person is unmeasured until a
  labeled-trajectory protocol exists (future work).
- ESP packet rate at the new location is assumed adequate; if it degrades,
  add a traffic generator (ping the AP) before recording the dataset —
  garbage-rate captures must not enter training.
