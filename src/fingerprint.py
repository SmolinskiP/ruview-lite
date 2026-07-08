"""Capture-session feature extraction and first fingerprint model.

This is intentionally small and offline-first. It reads the JSONL capture
sessions written by `server.py`, turns CSI windows into feature vectors, and
provides a kNN baseline model. Live inference should only be wired after this
model beats dumb baselines on held-out real captures.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from csi import decode_iq

EMPTY_LABELS = {"empty", "baseline", "quiet", "no_person", "none"}
MODEL_KIND = "knn_fingerprint_v2"


@dataclass
class FeatureTable:
    names: list[str]
    x: np.ndarray
    labels: list[str]
    sessions: list[str]
    anchors: list[dict | None]

    def to_dict(self) -> dict:
        return {
            "names": self.names,
            "x": self.x.tolist(),
            "labels": self.labels,
            "sessions": self.sessions,
            "anchors": self.anchors,
        }

    @classmethod
    def from_dict(cls, doc: dict) -> "FeatureTable":
        return cls(
            names=list(doc["names"]),
            x=np.asarray(doc["x"], dtype=np.float32),
            labels=list(doc["labels"]),
            sessions=list(doc["sessions"]),
            anchors=list(doc.get("anchors", [None] * len(doc["labels"]))),
        )


def label_is_presence(label: str) -> bool:
    return label.lower() not in EMPTY_LABELS


def stream_feature_dict(streams: dict[tuple[int, int], list[tuple[float, np.ndarray, int | None]]],
                        bins: int = 8, min_frames: int = 4) -> dict[str, float]:
    """Return one feature dict from per-stream window samples.

    `streams` is keyed by `(node_id, n_subcarriers)` and each value is a list
    of `(timestamp, amplitude_vector, rssi)`. The same function is used by
    offline capture loading and live model inference.
    """
    feats: dict[str, float] = {}
    for (node, n_sc), items in sorted(streams.items()):
        if len(items) < min_frames:
            continue
        amps = np.stack([a for _, a, _ in items])
        norm = amps / (amps.mean(axis=1, keepdims=True) + 1e-6)
        mean = norm.mean(axis=0)
        std = norm.std(axis=0)
        prefix = f"n{node}:s{n_sc}"
        for i, chunk in enumerate(np.array_split(mean, bins)):
            feats[f"{prefix}:mean_b{i}"] = float(chunk.mean())
        for i, chunk in enumerate(np.array_split(std, bins)):
            feats[f"{prefix}:std_b{i}"] = float(chunk.mean())
        feats[f"{prefix}:motion"] = float(std.mean())
        if len(norm) >= 2:
            delta = np.abs(np.diff(norm, axis=0)).mean(axis=0)
            for i, chunk in enumerate(np.array_split(delta, bins)):
                feats[f"{prefix}:delta_b{i}"] = float(chunk.mean())
            feats[f"{prefix}:delta"] = float(delta.mean())
        rssis = [float(r) for _, _, r in items if r is not None]
        if rssis:
            feats[f"{prefix}:rssi_mean"] = float(np.mean(rssis))
            feats[f"{prefix}:rssi_std"] = float(np.std(rssis))
    return feats


def vectorize_feature_dict(feats: dict[str, float], names: list[str]) -> np.ndarray:
    x = np.zeros((len(names),), dtype=np.float32)
    name_index = {name: i for i, name in enumerate(names)}
    for name, value in feats.items():
        i = name_index.get(name)
        if i is not None:
            x[i] = value
    return x


def build_feature_table(paths: list[str | Path], win_s: float = 5.0,
                        bins: int = 8, min_frames: int = 4) -> FeatureTable:
    """Build fixed-width feature vectors from capture JSONL files.

    Each output row is one time window inside one capture session. Features are
    keyed by node id and subcarrier count, so a 3-node setup keeps separate
    fingerprints per physical receiver.
    """
    rows: dict[tuple[str, int], dict] = {}
    streams: dict[tuple[str, int, int, int], list[tuple[float, np.ndarray, int | None]]] = {}

    for path in paths:
        with open(path) as f:
            session_id = Path(path).stem
            label = "unknown"
            anchor = None
            t0 = None
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("type") == "capture_start":
                    session_id = str(r.get("session_id") or session_id)
                    label = str(r.get("label") or label)
                    anchor = r.get("anchor")
                    continue
                if r.get("type") != "raw_csi":
                    continue
                t = float(r["timestamp"])
                if t0 is None:
                    t0 = t
                win = int((t - t0) // win_s)
                sid = str(r.get("session_id") or session_id)
                lab = str(r.get("label") or label)
                anc = r.get("anchor", anchor)
                row_key = (sid, win)
                rows.setdefault(row_key, {"label": lab, "anchor": anc})
                iq = decode_iq(bytes.fromhex(r["iq_hex"]))
                amp = np.abs(iq).astype(np.float32)
                node = int(r["node_id"])
                n_sc = int(r.get("subcarriers") or len(amp))
                streams.setdefault((sid, win, node, n_sc), []).append(
                    (t, amp, r.get("rssi"))
                )

    feature_dicts: list[dict[str, float]] = []
    labels: list[str] = []
    sessions: list[str] = []
    anchors: list[dict | None] = []

    for (sid, win) in sorted(rows):
        by_stream: dict[tuple[int, int], list[tuple[float, np.ndarray, int | None]]] = {}
        for (ss, ww, node, n_sc), items in streams.items():
            if ss != sid or ww != win:
                continue
            by_stream[(node, n_sc)] = items
        feats = stream_feature_dict(by_stream, bins=bins, min_frames=min_frames)
        if not feats:
            continue
        feature_dicts.append(feats)
        labels.append(str(rows[(sid, win)]["label"]))
        sessions.append(sid)
        anchors.append(rows[(sid, win)]["anchor"])

    names = sorted({k for d in feature_dicts for k in d})
    x = np.zeros((len(feature_dicts), len(names)), dtype=np.float32)
    name_index = {name: i for i, name in enumerate(names)}
    for r, feats in enumerate(feature_dicts):
        for name, value in feats.items():
            x[r, name_index[name]] = value
    return FeatureTable(names=names, x=x, labels=labels, sessions=sessions, anchors=anchors)


@dataclass
class KnnFingerprint:
    names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    x: np.ndarray
    labels: list[str]
    anchors: list[dict | None]
    meta: dict | None = None

    @classmethod
    def fit(cls, table: FeatureTable) -> "KnnFingerprint":
        if table.x.size == 0:
            raise ValueError("empty feature table")
        mean = table.x.mean(axis=0)
        scale = table.x.std(axis=0)
        scale[scale < 1e-6] = 1.0
        x = (table.x - mean) / scale
        return cls(table.names, mean, scale, x.astype(np.float32),
                   list(table.labels), list(table.anchors), meta={})

    def predict(self, x: np.ndarray, k: int = 5) -> dict:
        if x.ndim == 1:
            x = x[None, :]
        z = (x.astype(np.float32) - self.mean) / self.scale
        k = max(1, min(k, len(self.labels)))
        out = []
        for row in z:
            dist = np.linalg.norm(self.x - row, axis=1)
            idx = np.argsort(dist)[:k]
            weights = 1.0 / (dist[idx] + 1e-6)
            presence_score = float(sum(
                w for w, i in zip(weights, idx) if label_is_presence(self.labels[int(i)])
            ) / weights.sum())
            label_scores: dict[str, float] = {}
            for w, i in zip(weights, idx):
                lab = self.labels[int(i)]
                label_scores[lab] = label_scores.get(lab, 0.0) + float(w)
            label = max(label_scores.items(), key=lambda kv: kv[1])[0]
            anchors = [(self.anchors[int(i)], float(w)) for w, i in zip(weights, idx)
                       if _anchor_xy(self.anchors[int(i)]) is not None]
            position = None
            position_confidence = 0.0
            if anchors:
                sw = sum(w for _, w in anchors)
                position = {
                    "x": sum(_anchor_xy(a)[0] * w for a, w in anchors) / sw,
                    "y": sum(_anchor_xy(a)[1] * w for a, w in anchors) / sw,
                }
                pts = np.asarray([_anchor_xy(a) for a, _ in anchors], dtype=np.float32)
                p = np.asarray([position["x"], position["y"]], dtype=np.float32)
                spread = float(np.sqrt(np.average(np.sum((pts - p) ** 2, axis=1),
                                                  weights=[w for _, w in anchors])))
                position_confidence = float(np.clip(1.0 / (1.0 + spread), 0.0, 1.0))
            confidence = min(presence_score, position_confidence) if position else presence_score
            out.append({
                "label": label,
                "presence": presence_score >= 0.5,
                "presence_score": presence_score,
                "position": position,
                "position_confidence": position_confidence,
                "confidence": float(confidence),
                "neighbors": [{"label": self.labels[int(i)],
                               "anchor": self.anchors[int(i)],
                               "distance": float(dist[int(i)])}
                              for i in idx],
            })
        return out[0] if len(out) == 1 else {"predictions": out}

    def to_dict(self) -> dict:
        return {
            "type": MODEL_KIND,
            "names": self.names,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "x": self.x.tolist(),
            "labels": self.labels,
            "anchors": self.anchors,
            "meta": self.meta or {},
        }

    @classmethod
    def from_dict(cls, doc: dict) -> "KnnFingerprint":
        return cls(
            names=list(doc["names"]),
            mean=np.asarray(doc["mean"], dtype=np.float32),
            scale=np.asarray(doc["scale"], dtype=np.float32),
            x=np.asarray(doc["x"], dtype=np.float32),
            labels=list(doc["labels"]),
            anchors=list(doc.get("anchors", [])),
            meta=dict(doc.get("meta", {})),
        )


def _anchor_xy(anchor: dict | None) -> tuple[float, float] | None:
    if not isinstance(anchor, dict):
        return None
    if "x" not in anchor or "y" not in anchor:
        return None
    return float(anchor["x"]), float(anchor["y"])
