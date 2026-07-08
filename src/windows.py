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


def _pair_average(x: np.ndarray) -> np.ndarray:
    """Average adjacent pairs along the last axis (HT40 128 SC -> 64)."""
    return x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2).mean(axis=-1)


def build_node_image(t: np.ndarray, amp: np.ndarray,
                     base: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """One node's window -> [2, TIME_STEPS, N_SC] float32.

    ch0: gain-normalized amplitude resampled to a uniform TIME_STEPS grid
    (per-subcarrier linear interpolation — robust to uneven arrival).
    ch1: z-score of ch0 against the empty-room baseline, clipped to ±Z_CLIP;
    zeros when no baseline is available.
    """
    amp = np.asarray(amp, dtype=np.float32)
    if amp.shape[1] == 2 * N_SC:
        amp = _pair_average(amp)
        if base is not None:
            base = (_pair_average(base[0]), _pair_average(base[1]))
    norm = amp / (amp.mean(axis=1, keepdims=True) + 1e-6)
    if len(t) > 1:
        grid = np.linspace(t[0], t[-1], TIME_STEPS)
        res = np.empty((TIME_STEPS, norm.shape[1]), dtype=np.float32)
        for s in range(norm.shape[1]):
            res[:, s] = np.interp(grid, t, norm[:, s])
    else:
        res = np.repeat(norm[:1], TIME_STEPS, axis=0).astype(np.float32)
    if base is not None:
        mean, std = base
        std = np.where(std > 1e-6, std, np.nan)
        z = np.nan_to_num((res - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
        z = np.clip(z, -Z_CLIP, Z_CLIP).astype(np.float32)
    else:
        z = np.zeros_like(res)
    return np.stack([res, z])


def build_node_scalars(n_frames: int, rssis: list, has_baseline: bool,
                       win_s: float = WIN_S) -> np.ndarray:
    """[coverage, rssi_mean_norm, rssi_std_scaled, baseline_flag] float32."""
    coverage = min(1.0, n_frames / (EXPECTED_HZ * win_s))
    r = [float(x) for x in rssis if x is not None]
    rssi_mean = (float(np.mean(r)) + 60.0) / 30.0 if r else 0.0
    rssi_std = float(np.std(r)) / 10.0 if r else 0.0
    return np.asarray([coverage, rssi_mean, rssi_std,
                       1.0 if has_baseline else 0.0], dtype=np.float32)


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
