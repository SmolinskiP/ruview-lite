"""Live sensing pipeline: frames in → per-stream features → room state out.

The online counterpart of analysis/01: same math (baseline.py), incremental.
Frames arrive via feed() from either the UDP listener (source "live") or the
recording replayer (source "replay") — the source tag travels end-to-end into
the UI (README rule 1: replayed data must be visibly tagged).

Thresholds below are PROVISIONAL: they cannot be validated until the first
labeled recording exists (JOURNAL 2026-07-08 — the parent repo's recordings
carry no activity contrast). Revisit in the experiment that validates them.
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from baseline import EPS, RoomBaseline, normalize_gain

WINDOW_S = 5.0          # feature window; long enough for passive low-rate CSI
RING_S = 10.0           # per-stream frame history/rate display window
MIN_WIN_FRAMES = 4      # need this many frames in the window for a std
STALE_NODE_S = 12.0     # node considered offline after this silence
# Provisional detection thresholds (see module docstring):
DISTURB_ON = 0.75       # node disturbance to arm presence
DISTURB_OFF = 0.35      # hysteresis release level
ON_TICKS = 3            # consecutive ticks above ON to declare presence
OFF_SECS = 8.0          # seconds below OFF to clear presence
MIN_CALIB_RATE_HZ = 0.5  # bring-up gate: passive CSI can be well under 3 Hz
MIN_CALIB_FRAMES = 30    # absolute minimum frames to fit a weak baseline


@dataclass
class StreamState:
    node_id: int
    n_sc: int
    frames: deque = field(default_factory=deque)  # (t_mono, amp[np n_sc], rssi)
    total: int = 0
    last_rssi: int | None = None
    tx_mac: str | None = None
    channel: int | None = None

    def push(self, t_mono: float, amp: np.ndarray, rssi: int | None = None) -> None:
        self.frames.append((t_mono, amp, rssi))
        self.total += 1
        cutoff = t_mono - RING_S
        while self.frames and self.frames[0][0] < cutoff:
            self.frames.popleft()

    def window(self, now: float, win_s: float = WINDOW_S) -> np.ndarray | None:
        rows = [a for (t, a, _) in self.frames if t >= now - win_s]
        if len(rows) < MIN_WIN_FRAMES:
            return None
        return np.stack(rows)

    def window_items(self, now: float, win_s: float = WINDOW_S
                     ) -> list[tuple[float, np.ndarray, int | None]]:
        return [(t, a, r) for (t, a, r) in self.frames if t >= now - win_s]

    def rate_hz(self, now: float) -> float:
        rows = sum(1 for (t, _, _) in self.frames if t >= now - RING_S)
        return rows / RING_S


class CalibrationJob:
    """Collects frames for duration_s, then fits per-stream RoomBaselines."""

    def __init__(self, duration_s: float = 60.0):
        self.duration_s = duration_s
        self.started = time.monotonic()
        self.acc: dict[tuple[int, int], list[np.ndarray]] = {}

    def feed(self, key: tuple[int, int], amp: np.ndarray) -> None:
        self.acc.setdefault(key, []).append(amp)

    @property
    def progress(self) -> float:
        return min(1.0, (time.monotonic() - self.started) / self.duration_s)

    @property
    def done(self) -> bool:
        return self.progress >= 1.0

    def fit(self) -> tuple[dict[tuple[int, int], RoomBaseline], list[str]]:
        baselines, warnings = {}, []
        for key, rows in self.acc.items():
            rate = len(rows) / self.duration_s
            if rate < MIN_CALIB_RATE_HZ or len(rows) < MIN_CALIB_FRAMES:
                warnings.append(
                    f"stream {key}: only {len(rows)} frames / {rate:.1f} Hz during "
                    f"calibration — skipped (need ≥{MIN_CALIB_FRAMES} frames "
                    f"and ≥{MIN_CALIB_RATE_HZ} Hz)"
                )
                continue
            baselines[key] = RoomBaseline.fit(np.stack(rows))
        if not baselines:
            warnings.append("calibration produced no usable stream baselines")
        return baselines, warnings


class Pipeline:
    def __init__(self, state_dir: Path, source: str = "live"):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.source = source
        self.streams: dict[tuple[int, int], StreamState] = {}
        self.baselines: dict[tuple[int, int], RoomBaseline] = {}
        self.baseline_meta: dict = {}
        self.calib: CalibrationJob | None = None
        self.calib_warnings: list[str] = []
        self.presence = False
        self._above_ticks = 0
        self._last_above = 0.0
        self.last_frame_at = 0.0
        self._load_baseline()

    # ── ingest ──────────────────────────────────────────────────────────
    def feed(self, node_id: int, amp: np.ndarray, rssi: int | None = None,
             tx_mac: str | None = None, channel: int | None = None) -> None:
        now = time.monotonic()
        key = (node_id, len(amp))
        st = self.streams.get(key)
        if st is None:
            st = self.streams[key] = StreamState(node_id=node_id, n_sc=len(amp))
        st.push(now, amp, rssi)
        st.last_rssi = rssi
        st.tx_mac = tx_mac
        st.channel = channel
        self.last_frame_at = now
        if self.calib is not None and not self.calib.done:
            self.calib.feed(key, amp)

    # ── calibration ─────────────────────────────────────────────────────
    def start_calibration(self, duration_s: float = 60.0) -> None:
        self.calib = CalibrationJob(duration_s)
        self.calib_warnings = []

    def _maybe_finish_calibration(self) -> None:
        if self.calib is not None and self.calib.done:
            baselines, warnings = self.calib.fit()
            self.calib_warnings = warnings
            if baselines:
                self.baselines = baselines
                self.baseline_meta = {
                    "created": time.time(),
                    "duration_s": self.calib.duration_s,
                    "source": self.source,
                }
                self._save_baseline()
            self.calib = None

    def _baseline_path(self) -> Path:
        return self.state_dir / "baseline.json"

    def _save_baseline(self) -> None:
        doc = {"meta": self.baseline_meta,
               "streams": {f"{k[0]}:{k[1]}": b.to_dict()
                           for k, b in self.baselines.items()}}
        self._baseline_path().write_text(json.dumps(doc))

    def _load_baseline(self) -> None:
        p = self._baseline_path()
        if not p.exists():
            return
        doc = json.loads(p.read_text())
        self.baseline_meta = doc.get("meta", {})
        source = self.baseline_meta.get("source")
        if source and source != self.source:
            self.calib_warnings.append(
                f"ignored {source} baseline while running source={self.source}; recalibrate"
            )
            self.baseline_meta = {}
            return
        for skey, d in doc.get("streams", {}).items():
            node, n_sc = (int(x) for x in skey.split(":"))
            self.baselines[(node, n_sc)] = RoomBaseline.from_dict(d)

    # ── state snapshot ──────────────────────────────────────────────────
    def _stream_features(self, st: StreamState, now: float):
        base = self.baselines.get((st.node_id, st.n_sc))
        win = st.window(now)
        if base is None or win is None:
            return None
        norm = normalize_gain(win)
        std = np.where(base.std > EPS, base.std, np.nan)
        m = base.mask
        motion = float(np.nanmean((norm.std(axis=0) / std)[m]))
        presz = float(np.nanmean((np.abs(norm.mean(axis=0) - base.mean) / std)[m]))
        return motion, presz

    def snapshot(self) -> dict:
        now = time.monotonic()
        self._maybe_finish_calibration()

        nodes: dict[int, dict] = {}
        for key, st in self.streams.items():
            rate = st.rate_hz(now)
            alive = st.frames and (now - st.frames[-1][0]) < STALE_NODE_S
            node = nodes.setdefault(st.node_id, {
                "id": st.node_id, "alive": bool(alive), "rate_hz": 0.0,
                "streams": [], "disturbance": 0.0, "motion": None, "presz": None,
                "rssi": st.last_rssi, "tx_mac": st.tx_mac, "channel": st.channel,
            })
            node["alive"] = node["alive"] or bool(alive)
            node["rate_hz"] += round(rate, 1)
            feats = self._stream_features(st, now) if alive else None
            entry = {"n_sc": st.n_sc, "rate_hz": round(rate, 1),
                     "calibrated": key in self.baselines}
            if feats is not None:
                motion, presz = feats
                entry.update(motion=round(motion, 3), presz=round(presz, 3))
                disturb = max(0.0, motion - 1.0) + max(0.0, presz - 1.0)
                if disturb >= node["disturbance"]:
                    node.update(disturbance=round(disturb, 3),
                                motion=round(motion, 3), presz=round(presz, 3))
            node["streams"].append(entry)

        # presence with hysteresis over the max node disturbance
        top = max((n["disturbance"] for n in nodes.values()), default=0.0)
        if top > DISTURB_ON:
            self._above_ticks += 1
            self._last_above = now
        else:
            self._above_ticks = 0
        if not self.presence and self._above_ticks >= ON_TICKS:
            self.presence = True
        if self.presence and top < DISTURB_OFF and (now - self._last_above) > OFF_SECS:
            self.presence = False

        calibrated = bool(self.baselines)
        return {
            "t": time.time(),
            "source": self.source if (now - self.last_frame_at) < STALE_NODE_S
                      else "no-data",
            "calibration": {
                "state": ("calibrating" if self.calib is not None
                          else "ready" if calibrated else "uncalibrated"),
                "progress": self.calib.progress if self.calib else None,
                "meta": self.baseline_meta or None,
                "warnings": self.calib_warnings,
            },
            "presence": self.presence,
            "nodes": sorted(nodes.values(), key=lambda n: n["id"]),
        }
