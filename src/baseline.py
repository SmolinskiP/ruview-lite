"""Empty-room baseline calibration + statistical presence features. No ML.

Pipeline per stream (one node, one subcarrier count):

1. Per-frame gain normalization: divide each frame's amplitudes by the frame
   mean. ESP32 CSI amplitude is modulated by AGC/tx-power, so absolute scale
   is unreliable; the *shape* across subcarriers is the signal.
2. Baseline: per-subcarrier mean/std of normalized amplitude over an
   empty-room slice (Welford, so the same code runs online on live frames).
3. Informative-subcarrier mask: drop DC/guard subcarriers (near-zero baseline
   amplitude) — they carry no channel information.
4. Windowed features:
   - motion_score: temporal std within the window, relative to baseline std.
     Empty room ≈ 1, movement ≫ 1.
   - presence_z:  |window mean − baseline mean| / baseline std, averaged over
     informative subcarriers. Detects a *still* body as a static multipath
     deviation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-6


class Welford:
    """Streaming per-subcarrier mean/std. Feed normalized frames one by one."""

    def __init__(self, n_sc: int):
        self.n = 0
        self.mean = np.zeros(n_sc, dtype=np.float64)
        self.m2 = np.zeros(n_sc, dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    @property
    def std(self) -> np.ndarray:
        if self.n < 2:
            return np.full_like(self.mean, np.nan)
        return np.sqrt(self.m2 / (self.n - 1))


@dataclass
class RoomBaseline:
    """Empty-room fingerprint for one stream."""

    mean: np.ndarray  # [n_sc] per-subcarrier mean of normalized amplitude
    std: np.ndarray   # [n_sc]
    mask: np.ndarray  # [n_sc] bool, True = informative subcarrier
    n_frames: int

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(),
                "mask": self.mask.astype(int).tolist(), "n_frames": self.n_frames}

    @classmethod
    def from_dict(cls, d: dict) -> "RoomBaseline":
        return cls(mean=np.asarray(d["mean"]), std=np.asarray(d["std"]),
                   mask=np.asarray(d["mask"], dtype=bool), n_frames=int(d["n_frames"]))

    @classmethod
    def fit(cls, amp: np.ndarray, mask_rel_thresh: float = 0.10) -> "RoomBaseline":
        """Fit from [T, n_sc] raw amplitudes of an empty-room slice.

        mask_rel_thresh: subcarriers whose mean raw amplitude is below this
        fraction of the frame-median subcarrier are considered guard/null.
        """
        raw_mean = amp.mean(axis=0)
        mask = raw_mean > mask_rel_thresh * np.median(raw_mean)
        norm = normalize_gain(amp)
        w = Welford(amp.shape[1])
        for frame in norm:
            w.update(frame)
        return cls(mean=w.mean, std=w.std, mask=mask, n_frames=w.n)


def normalize_gain(amp: np.ndarray) -> np.ndarray:
    """Divide each frame by its mean amplitude (AGC robustness). [T,S]->[T,S]."""
    return amp / (amp.mean(axis=1, keepdims=True) + EPS)


def window_features(t: np.ndarray, amp: np.ndarray, base: RoomBaseline,
                    win_s: float = 1.0):
    """Windowed presence features for one stream.

    Returns (win_t, motion_score, presence_z), each [n_windows]. Windows with
    fewer than 4 frames are skipped (not enough samples for a std).
    """
    norm = normalize_gain(amp)
    std = np.where(base.std > EPS, base.std, np.nan)
    m = base.mask

    idx = ((t - t[0]) // win_s).astype(np.int64)
    out_t, out_motion, out_presz = [], [], []
    for w in np.unique(idx):
        rows = norm[idx == w]
        if rows.shape[0] < 4:
            continue
        motion = np.nanmean((rows.std(axis=0) / std)[m])
        presz = np.nanmean((np.abs(rows.mean(axis=0) - base.mean) / std)[m])
        out_t.append(t[idx == w][0])
        out_motion.append(motion)
        out_presz.append(presz)
    return (np.asarray(out_t), np.asarray(out_motion), np.asarray(out_presz))
