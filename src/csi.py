"""Load ADR-018 CSI data into numpy arrays.

Two sources share the decoded representation:
- offline: `.csi.jsonl` recordings (see docs/DATA-FORMAT.md),
- live: raw UDP frames (20-byte header + int8 I/Q payload).

Streams are keyed by (node_id, n_subcarriers) because a single node can emit
both HT20 (64 SC) and HT40 (128 SC) frames.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CSI_MAGIC = 0xC5110001      # parent ADR-018 frame, 20-byte header
CSI_MAGIC_V2 = 0xC5110008   # ruview-lite v2 frame: + channel, flags, TX MAC
HEADER_SIZE = 20
HEADER_SIZE_V2 = 28


@dataclass
class Stream:
    """One node's frames at one subcarrier count, time-ordered."""

    node_id: int
    n_sc: int
    t: np.ndarray    # [T] unix seconds (host receive time), float64
    amp: np.ndarray  # [T, n_sc] amplitude = hypot(I, Q), float32

    @property
    def duration_s(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0

    @property
    def rate_hz(self) -> float:
        d = self.duration_s
        return len(self.t) / d if d > 0 else 0.0


def decode_iq(payload: bytes) -> np.ndarray:
    """int8 [imag, real] pairs -> complex64 [n_sc]."""
    raw = np.frombuffer(payload, dtype=np.int8).astype(np.float32)
    pairs = raw.reshape(-1, 2)
    return pairs[:, 1] + 1j * pairs[:, 0]


def parse_udp_frame(datagram: bytes) -> tuple[int, int, np.ndarray, dict] | None:
    """Wire frame -> (node_id, rssi_dbm, complex I/Q, extra) or None if invalid.

    Handles both the parent ADR-018 v1 frame (magic 0xC5110001, 20-byte
    header, extra={}) and the ruview-lite v2 frame (magic 0xC5110004,
    28-byte header; extra carries tx_mac and channel). v2 layout is defined
    in docs/DATA-FORMAT.md and must stay in sync with the firmware patch.
    """
    if len(datagram) < HEADER_SIZE + 2:
        return None
    magic, node_id, _n_ant, n_sc = struct.unpack_from("<IBBH", datagram, 0)
    if magic == CSI_MAGIC:
        header, extra = HEADER_SIZE, {}
    elif magic == CSI_MAGIC_V2:
        if len(datagram) < HEADER_SIZE_V2 + 2:
            return None
        channel = datagram[20]
        mac = datagram[22:28]
        header = HEADER_SIZE_V2
        extra = {"tx_mac": mac.hex(":"), "channel": channel}
    else:
        return None
    payload = datagram[header:header + 2 * n_sc]
    if len(payload) != 2 * n_sc:
        return None
    rssi = struct.unpack_from("<b", datagram, 16)[0]
    return node_id, rssi, decode_iq(payload), extra


def load_streams(path: str | Path, t_start: float | None = None,
                 t_end: float | None = None) -> dict[tuple[int, int], Stream]:
    """Load a .csi.jsonl recording into per-(node, n_sc) streams.

    t_start/t_end are offsets in seconds relative to the first frame,
    letting callers slice long recordings without loading everything.
    """
    ts: dict[tuple[int, int], list[float]] = {}
    amps: dict[tuple[int, int], list[np.ndarray]] = {}
    t0: float | None = None

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("type") != "raw_csi":
                continue
            t = float(r["timestamp"])
            if t0 is None:
                t0 = t
            rel = t - t0
            if t_start is not None and rel < t_start:
                continue
            if t_end is not None and rel > t_end:
                break  # recordings are time-ordered
            iq = decode_iq(bytes.fromhex(r["iq_hex"]))
            key = (int(r["node_id"]), len(iq))
            ts.setdefault(key, []).append(t)
            amps.setdefault(key, []).append(np.abs(iq).astype(np.float32))

    return {
        key: Stream(node_id=key[0], n_sc=key[1],
                    t=np.asarray(ts[key]), amp=np.stack(amps[key]))
        for key in ts
    }
