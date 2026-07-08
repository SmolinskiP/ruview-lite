# Positioning plan

This document defines what ruview-lite may and may not render as a person
position.

## Hard boundary

Do not infer a person marker from AP-to-node line geometry or from the current
maximum disturbance. That assumes the room is occupied, usually assumes one
person, and produces a fake location when the RF evidence is ambiguous.

The live map may render:
- node status and raw CSI summaries;
- calibrated presence/disturbance values with clear labels;
- a position or occupancy heatmap only when it comes from a trained model that
  beats dumb baselines on held-out real captures from this deployment.

## What the current hardware can observe

The current setup is one Wi-Fi AP transmitter plus three ESP32-S3 single-radio
receivers. Each node observes how the room changes the complex CSI for packets
it receives. This gives useful subcarrier amplitude and phase variation, but
it is not a direct camera-like measurement.

Consequences:
- AoA/ToF localization methods such as SpotFi are not the right first path
  here: they rely on antenna arrays / multi-antenna CSI and careful phase
  handling.
- Classic radio tomographic imaging needs many crossing links for a spatial
  inverse problem. Three AP-to-node links are too sparse for a real silhouette.
- A practical 3-node path is supervised fingerprinting / occupancy-grid
  modeling: learn how CSI windows look when a person is at labeled positions in
  this room.

## Product stages

1. Empty-vs-occupied detector
   - Labels: `empty`, `occupied`.
   - Output: `presence`, confidence, and unknown state.
   - Baselines: majority class and threshold-only detector.

2. Single-person occupancy grid
   - Labels: clicked map anchor `(x, y)` while one person stands/moves there.
   - Output: a soft grid heatmap, optional centroid only if confidence is high.
   - Baselines: training-anchor centroid, nearest-active-node/link, and
     nearest-neighbor fingerprint.

3. Multi-person occupancy
   - Labels: explicit two-person/multi-person captures.
   - Output: multiple blobs only if the model was trained and evaluated for
     that case.
   - Rule: never split one uncertain blob into multiple people in the UI.

## Capture protocol for the first useful dataset

For each hardware placement:

1. Draw the room roughly and place AP/nodes on the map.
2. Record at least 2-5 minutes of `empty`.
3. Pick anchor points on the map, spaced roughly 0.5-1.0 m where practical.
4. At every anchor, record 30-60 seconds with one person:
   - standing still;
   - turning through a few orientations;
   - small movement inside that anchor cell.
5. Repeat a few anchors on a later session after restarting nodes/server. This
   gives a held-out session split that catches overfitting.
6. Optional later: walking paths and two-person captures, but these must be
   separate labels.

## Feature/model path

Input windows should include more than RSSI:
- normalized CSI amplitude per subcarrier;
- amplitude deltas against the empty baseline;
- phase statistics after sanity filtering;
- subcarrier correlation / selected stable subcarriers;
- short-time motion/Doppler-style energy over 2-5 s windows;
- per-node rate/quality metadata so bad windows can be rejected.

First models should be boring and auditable:
- kNN as a tripwire baseline;
- logistic regression / random forest / gradient boosting for occupancy cells;
- only then a small temporal model if the simple models plateau.

The live server should expose model output as explicit fields such as
`occupancy_grid`, `persons`, `confidence`, and `unknown_reason`. The browser
should render only those fields, never recreate inference in JavaScript.

## References checked

- Espressif ESP-CSI docs: CSI exposes amplitude/phase/subcarrier channel
  information and is richer than RSSI, but it is still an indirect RF channel
  measurement.
- Espressif esp-csi repository: human/environment sensing comes from analyzing
  channel changes, including amplitude, phase, and delay indicators.
- SpotFi: decimeter localization estimates AoA/ToF using CSI and antenna-array
  phase structure; this is not directly available from three independent
  single-radio ESP receivers.
- CSI fingerprinting literature: passive indoor positioning commonly builds an
  offline fingerprint database at reference points, then compares online CSI
  windows to that database.
- Radio tomographic imaging: real imaging uses many links and solves an
  ill-posed inverse problem; three sparse links are not enough for a real body
  shape.
