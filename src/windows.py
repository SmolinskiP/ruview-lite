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


def build_node_image(t: np.ndarray, amp: np.ndarray,
                     base: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """One node's window -> [2, TIME_STEPS, N_SC] float32.

    ch0: gain-normalized amplitude resampled to a uniform TIME_STEPS grid
    (per-subcarrier linear interpolation — robust to uneven arrival).
    ch1: z-score of ch0 against the empty-room baseline, clipped to ±Z_CLIP;
    zeros when no baseline is available.

    Frames wider than N_SC are ESP-IDF CSI buffers with extra sections
    appended (64/128/192 = LLTF / +HT-LTF / +STBC, JOURNAL experiment 02);
    the first 64 entries are always the standard LLTF ordering, so we slice
    that section rather than resample. Callers must not pass frames narrower
    than N_SC.
    """
    amp = np.asarray(amp, dtype=np.float32)
    if amp.shape[1] < N_SC:
        raise ValueError(f"frame has {amp.shape[1]} < {N_SC} subcarriers")
    if amp.shape[1] > N_SC:
        amp = amp[:, :N_SC]
        if base is not None:
            base = (base[0][:N_SC], base[1][:N_SC])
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


@dataclass
class Window:
    """One 4 s training/inference sample."""
    session_id: str
    label: str
    presence: int
    xy: tuple[float, float] | None
    nodes: dict[int, tuple[np.ndarray, np.ndarray]]  # id -> (image, scalars)


def _window_nodes(frames: dict[tuple[int, int], list],
                  baselines: dict) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per-node tensors from {(node, n_sc): [(t, amp, rssi), ...]}.

    If a node emits several subcarrier counts in one window, the stream with
    the most frames wins (in practice nodes emit one).
    """
    per_node: dict[int, tuple[int, list, tuple | None]] = {}
    for (node, n_sc), items in frames.items():
        if n_sc < N_SC or len(items) < MIN_FRAMES:
            continue
        prev = per_node.get(node)
        if prev is None or len(items) > prev[0]:
            per_node[node] = (len(items), items, baselines.get((node, n_sc)))
    out = {}
    for node, (_, items, base) in per_node.items():
        items = sorted(items, key=lambda x: x[0])
        t = np.asarray([x[0] for x in items], dtype=np.float64)
        amp = np.stack([x[1] for x in items])
        rssis = [x[2] for x in items]
        out[node] = (build_node_image(t, amp, base),
                     build_node_scalars(len(items), rssis, base is not None))
    return out


def load_capture_windows(paths, baselines: dict, current_geo_hash: str | None = None,
                         win_s: float = WIN_S, stride_s: float = STRIDE_S
                         ) -> tuple[list[Window], dict]:
    """Cut labeled capture sessions into overlapping training windows.

    Overlap between windows is fine because evaluation always splits by
    session, never by window. Sessions with untrainable labels (debug etc.)
    or a geometry snapshot that mismatches current_geo_hash are skipped.
    """
    windows: list[Window] = []
    report = {"sessions_used": [], "sessions_skipped": {}, "geo_hashes": {}}
    for path in paths:
        session_id, label, anchor, room = Path(path).stem, "unknown", None, None
        frames: dict[tuple[int, int], list] = {}
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("type") == "capture_start":
                    session_id = str(r.get("session_id") or session_id)
                    label = str(r.get("label") or label)
                    anchor = r.get("anchor")
                    room = r.get("room")
                elif r.get("type") == "raw_csi":
                    iq = decode_iq(bytes.fromhex(r["iq_hex"]))
                    amp = np.abs(iq).astype(np.float32)
                    key = (int(r["node_id"]), len(amp))
                    frames.setdefault(key, []).append(
                        (float(r["timestamp"]), amp, r.get("rssi")))
        pres = presence_label(label)
        if pres is None:
            report["sessions_skipped"][session_id] = f"untrainable label {label!r}"
            continue
        geo = geometry_hash(room) if room else None
        report["geo_hashes"][session_id] = geo
        if current_geo_hash is not None and geo != current_geo_hash:
            report["sessions_skipped"][session_id] = (
                f"geometry {geo} != current {current_geo_hash}")
            continue
        all_t = [t for items in frames.values() for (t, _, _) in items]
        if not all_t:
            report["sessions_skipped"][session_id] = "no frames"
            continue
        t0, t1 = min(all_t), max(all_t)
        xy = None
        if isinstance(anchor, dict) and "x" in anchor and "y" in anchor:
            xy = (float(anchor["x"]), float(anchor["y"]))
        n_before = len(windows)
        start = t0
        while start + win_s <= t1 + 1e-9:
            in_win = {k: [it for it in items if start <= it[0] < start + win_s]
                      for k, items in frames.items()}
            nodes = _window_nodes(in_win, baselines)
            if nodes:
                windows.append(Window(session_id=session_id, label=label,
                                      presence=pres, xy=xy, nodes=nodes))
            start += stride_s
        if len(windows) > n_before:
            report["sessions_used"].append(session_id)
        else:
            report["sessions_skipped"][session_id] = "no window had enough frames"
    return windows, report
