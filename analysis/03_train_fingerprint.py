"""Experiment 03 — train/evaluate the first CSI fingerprint model.

Protocol:
- Input: ruview-lite `data/captures/*.jsonl` files made with live ESP data.
- Rows: 5 s CSI windows by default, grouped by session id. This is deliberately
  slow because the current passive ESP stream is low-rate/bursty.
- Presence task: labels in EMPTY_LABELS are negative, all others positive.
  Evaluation is leave-one-session-out. Report kNN accuracy next to the dumb
  majority-class baseline.
- Position task: only rows with `anchor: {"x": ..., "y": ...}` participate.
  Evaluation is leave-one-session-out mean Euclidean error. Report kNN error
  next to the dumb centroid-of-training-anchors baseline.

No production claim is allowed from this script unless kNN beats the matching
dumb baseline on held-out real captures.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fingerprint import (  # noqa: E402
    FeatureTable,
    KnnFingerprint,
    build_feature_table,
    label_is_presence,
)


def subset(table: FeatureTable, keep: list[bool]) -> FeatureTable:
    idx = np.asarray(keep, dtype=bool)
    return FeatureTable(
        names=table.names,
        x=table.x[idx],
        labels=[v for v, k in zip(table.labels, keep) if k],
        sessions=[v for v, k in zip(table.sessions, keep) if k],
        anchors=[v for v, k in zip(table.anchors, keep) if k],
    )


def anchor_xy(anchor):
    if isinstance(anchor, dict) and "x" in anchor and "y" in anchor:
        return np.asarray([float(anchor["x"]), float(anchor["y"])], dtype=np.float32)
    return None


def eval_presence(table: FeatureTable, k: int) -> None:
    sessions = sorted(set(table.sessions))
    if len(sessions) < 2 or len(set(label_is_presence(l) for l in table.labels)) < 2:
        print("presence eval: need >=2 sessions and both empty/non-empty labels")
        return

    correct = base_correct = total = 0
    for sid in sessions:
        train_mask = [s != sid for s in table.sessions]
        test_mask = [s == sid for s in table.sessions]
        train = subset(table, train_mask)
        test = subset(table, test_mask)
        if not len(train.labels) or not len(test.labels):
            continue
        majority = np.mean([label_is_presence(l) for l in train.labels]) >= 0.5
        model = KnnFingerprint.fit(train)
        for x, lab in zip(test.x, test.labels):
            y = label_is_presence(lab)
            pred = bool(model.predict(x, k=k)["presence"])
            correct += int(pred == y)
            base_correct += int(majority == y)
            total += 1

    if total:
        print(f"presence LOO windows={total}: kNN={correct/total:.1%} "
              f"majority_baseline={base_correct/total:.1%}")


def eval_position(table: FeatureTable, k: int) -> None:
    has_anchor = [anchor_xy(a) is not None for a in table.anchors]
    anchored = subset(table, has_anchor)
    sessions = sorted(set(anchored.sessions))
    if len(sessions) < 2:
        print("position eval: need anchor captures from >=2 sessions")
        return

    errs, base_errs = [], []
    for sid in sessions:
        train = subset(anchored, [s != sid for s in anchored.sessions])
        test = subset(anchored, [s == sid for s in anchored.sessions])
        if not len(train.labels) or not len(test.labels):
            continue
        model = KnnFingerprint.fit(train)
        train_xy = np.stack([anchor_xy(a) for a in train.anchors])
        centroid = train_xy.mean(axis=0)
        for x, anchor in zip(test.x, test.anchors):
            truth = anchor_xy(anchor)
            pred = model.predict(x, k=k)["position"]
            if pred is None:
                continue
            p = np.asarray([pred["x"], pred["y"]], dtype=np.float32)
            errs.append(float(np.linalg.norm(p - truth)))
            base_errs.append(float(np.linalg.norm(centroid - truth)))

    if errs:
        print(f"position LOO anchors={len(errs)}: kNN_mean_error={np.mean(errs):.2f} m "
              f"centroid_baseline={np.mean(base_errs):.2f} m")
    else:
        print("position eval: no usable anchor predictions")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", nargs="+", help="capture JSONL files")
    ap.add_argument("--model-out", default="state/fingerprint-model.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--win-s", type=float, default=5.0)
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--min-frames", type=int, default=4)
    args = ap.parse_args()

    table = build_feature_table(args.captures, win_s=args.win_s,
                                bins=args.bins, min_frames=args.min_frames)
    print(f"feature table: rows={len(table.labels)} dims={len(table.names)} "
          f"sessions={len(set(table.sessions))} labels={sorted(set(table.labels))}")
    if not len(table.labels):
        raise SystemExit("no feature rows; captures too short or empty")

    eval_presence(table, args.k)
    eval_position(table, args.k)

    model = KnnFingerprint.fit(table)
    model.meta = {
        "created": __import__("time").time(),
        "captures": [str(p) for p in args.captures],
        "win_s": args.win_s,
        "bins": args.bins,
        "min_frames": args.min_frames,
        "k": args.k,
        "rows": len(table.labels),
        "sessions": sorted(set(table.sessions)),
        "labels": sorted(set(table.labels)),
        "supports_max_people": 1,
    }
    out = Path(args.model_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model.to_dict()))
    print(f"wrote model: {out}")


if __name__ == "__main__":
    main()
