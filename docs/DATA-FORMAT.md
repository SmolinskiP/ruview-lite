# Data formats

## ADR-018 UDP wire frame (ESP32 → host)

Authoritative source: `../firmware/esp32-csi-node/main/csi_collector.c`
(`csi_serialize_frame`). One UDP datagram per CSI capture. Little-endian.

| Offset | Size | Field |
|--------|------|-------|
| 0      | 4    | Magic `0xC5110001` (LE) |
| 4      | 1    | Node ID (u8, from NVS provisioning) |
| 5      | 1    | Number of antennas (u8; ESP32-S3 reports 1) |
| 6      | 2    | Number of subcarriers (LE u16) = `iq_len / (2 * n_antennas)` |
| 8      | 4    | Frequency MHz (LE u32, derived from channel) |
| 12     | 4    | Sequence number (LE u32, per-node counter) |
| 16     | 1    | RSSI (i8, dBm) |
| 17     | 1    | Noise floor (i8, dBm) |
| 18     | 2    | Reserved |
| 20     | …    | I/Q payload: raw bytes from the ESP-IDF CSI callback |

I/Q payload: consecutive `int8` pairs per subcarrier. Per ESP-IDF convention
the pair order is **[imag, real]**. Amplitude = `hypot(I, Q)` (pair order is
irrelevant for amplitude; it matters for phase work).

Frame sizes seen in real captures:
- HT20: 64 subcarriers → 128-byte payload → 148-byte frame.
- HT40: 128 subcarriers → 256-byte payload → 276-byte frame.
A single node can emit both (depends on the received frame's bandwidth), so
consumers must key streams by `(node_id, n_subcarriers)`.

The 64-entry HT20 layout is the standard LLTF ordering: it includes DC/null and
guard subcarriers whose I/Q is ~0 (the first pair in real captures is `00 00`).
Consumers must mask non-informative subcarriers by baseline amplitude rather
than assume all 64 carry signal.

## Raw-CSI v2 wire frame (ruview-lite firmware patch)

Magic **`0xC5110008`** (next free slot in the firmware's `0xC511000x` magic
registry, see `rv_feature_state.h`), header **28 bytes**. Defined by
`firmware/csi-frame-v2.patch` (applied to the parent firmware tree);
`src/csi.py` parses both v1 and v2; `tests/test_csi.py` is the byte-level
tripwire.

Motivation (JOURNAL 2026-07-08): without a TX MAC a promiscuous capture mixes
several transmitters into one stream, which is unusable for per-link sensing.

| Offset | Size | Field |
|--------|------|-------|
| 0–17   | 18   | identical to v1 (magic differs) |
| 18     | 1    | PPDU type (parent ADR-110 HE tagging when enabled, else 0) |
| 19     | 1    | Flags: ADR-110 bits 0/2/4; **bit5 = ADR-060 MAC filter active** |
| 20     | 1    | Primary channel (u8, `rx_ctrl.channel`) |
| 21     | 1    | Reserved |
| 22–27  | 6    | Transmitter MAC (`info->mac`) |
| 28–…   | …    | I/Q payload (unchanged) |

⚠ Patch status: **written, not yet compiled or hardware-tested** — no ESP-IDF
toolchain on this machine and no ESP32 connected (2026-07-08). Verify on
hardware before trusting; the ADR-060 `--filter-mac` provisioning path is the
zero-firmware-risk fallback (filter to the AP MAC on-device, keep v1 frames).

## Recording format `.csi.jsonl`

Produced by the parent repo's recorder from live UDP. One JSON object per line:

```json
{
  "timestamp": 1775182186.9577758,   // host receive time, unix float seconds
  "node_id": 2,
  "magic": "0xC5110001",
  "size": 148,                        // full wire frame size (20 + payload)
  "rssi": 1,                          // ⚠ anomaly: see note below
  "type": "raw_csi",
  "iq_hex": "00000f03...",           // hex of the I/Q payload ONLY (no header)
  "subcarriers": 64
}
```

⚠ `rssi` in the existing recordings is a constant `1` — the recorder appears
to have read the wrong header byte. Do not use it; treat amplitude-derived
features as the only signal. (Live pipeline should re-derive RSSI from wire
offset 16.)

Known recordings (parent repo `data/recordings/`, captured 2026-04-03 on real
hardware, 2 nodes):

| File | Duration | Frames | Label |
|------|----------|--------|-------|
| `pretrain-1775182186.csi.jsonl` | 120 s | 5,783 (node1: 2,897, node2: 2,886) | "mixed-activity" (person moving) |
| `overnight-1775217646.csi.jsonl` | overnight | ~135k lines, 59 MB | unlabeled; long quiet stretches expected |

No ground truth exists for either recording beyond the labels above — any
evaluation against them must state its assumptions (see JOURNAL).

## ruview-lite capture sessions

Produced by `src/server.py` through `/api/recording/start` and
`/api/recording/stop`. One JSON object per line. A session starts with:

```json
{
  "type": "capture_start",
  "session_id": "20260708-123456-deadbeef",
  "timestamp": 1783510000.0,
  "label": "anchor",
  "note": "anchor 1.5,2.0",
  "anchor": {"x": 1.5, "y": 2.0},
  "room": {"ap": {"x": 0, "y": 0}, "nodes": []}
}
```

Each live CSI frame written during that session includes the session label and,
for anchor captures, the same map coordinate:

```json
{
  "type": "raw_csi",
  "session_id": "20260708-123456-deadbeef",
  "timestamp": 1783510001.25,
  "label": "anchor",
  "anchor": {"x": 1.5, "y": 2.0},
  "node_id": 1,
  "magic": "0xC5110001",
  "size": 148,
  "rssi": -81,
  "subcarriers": 64,
  "iq_hex": "00000f03...",
  "tx_mac": null,
  "channel": null
}
```

The first position model requires both negative (`empty`) captures and positive
anchor captures. A live model trained without either side must be treated as
unavailable.
