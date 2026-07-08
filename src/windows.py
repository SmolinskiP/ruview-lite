"""Shared CSI window building for offline training and live inference.

One window = WIN_S seconds of multi-node CSI turned into per-node tensors:
image [2, TIME_STEPS, N_SC] (gain-normalized amplitude + baseline z-score)
and scalars [coverage, rssi_mean, rssi_std, baseline_flag]. Both the
training-set builder (analysis/04) and the live server use THIS code —
one code path, no train/serve skew.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from csi import decode_iq

WIN_S = 4.0
STRIDE_S = 1.0
TIME_STEPS = 64
N_SC = 64
MIN_FRAMES = 8
Z_CLIP = 6.0
EXPECTED_HZ = 20.0

EMPTY_LABELS = {"empty", "baseline", "quiet", "no_person", "none"}
PRESENCE_LABELS = {"anchor", "walking", "standing", "sitting"}


def presence_label(label: str) -> int | None:
    """0 = empty, 1 = person present, None = not usable for training."""
    lab = (label or "").strip().lower()
    if lab in EMPTY_LABELS:
        return 0
    if lab in PRESENCE_LABELS:
        return 1
    return None


def geometry_hash(room: dict) -> str:
    """Fingerprint of the RF-relevant geometry: AP + real node positions.

    Coordinates round to 0.1 m (below sensing resolution — map-drag jitter
    must not fork the dataset). Walls are presentation-only and excluded;
    planned ghost nodes carry no data and are excluded.
    """
    pts: list = []
    ap = room.get("ap")
    if isinstance(ap, dict) and "x" in ap:
        pts.append(["ap", round(float(ap["x"]), 1), round(float(ap["y"]), 1)])
    for n in room.get("nodes", []) or []:
        if not isinstance(n, dict) or n.get("planned") or "x" not in n:
            continue
        pts.append([f"n{n.get('id')}", round(float(n["x"]), 1), round(float(n["y"]), 1)])
    pts.sort()
    return hashlib.sha1(json.dumps(pts).encode()).hexdigest()[:12]


def load_baseline_arrays(path: str | Path
                         ) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """(node_id, n_sc) -> (mean, std) from a state/baseline.json document."""
    p = Path(path)
    if not p.exists():
        return {}
    doc = json.loads(p.read_text())
    out: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for skey, d in doc.get("streams", {}).items():
        node, n_sc = (int(x) for x in skey.split(":"))
        out[(node, n_sc)] = (np.asarray(d["mean"], dtype=np.float32),
                             np.asarray(d["std"], dtype=np.float32))
    return out
