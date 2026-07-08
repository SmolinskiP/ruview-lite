"""Experiment 04 — train/evaluate the CSI position ensemble.

Protocol (README rule 2 — the numbers below mean nothing without this):
- Input: labeled `data/captures/*.jsonl` from live ESP nodes. Sessions with
  untrainable labels (debug etc.) or a geometry snapshot that mismatches the
  current room are excluded and listed.
- Rows: 4 s windows, 1 s stride, grouped by session.
- Evaluation: leave-one-session-out. Presence = all windows; position = only
  anchor windows. Full ensembles are retrained per fold (quality > time).
- Baselines reported next to the net: majority-class + centroid-of-training-
  anchors + the kNN fingerprint (src/fingerprint.py) evaluated on the SAME
  session splits with its own features.
- The final ensemble trains on all usable sessions; the LOSO report is stored
  inside the checkpoint. The server refuses checkpoints that do not beat the
  baselines — this script writes the report either way and says so honestly.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fingerprint import (FeatureTable, KnnFingerprint, build_feature_table,  # noqa: E402
                         label_is_presence)
from model import (XyNorm, beats_baselines, compute_embeddings, ood_threshold,  # noqa: E402
                   predict_window, save_checkpoint, train_ensemble)
from windows import (EMPTY_LABELS, PRESENCE_LABELS, geometry_hash,  # noqa: E402
                     load_baseline_arrays, load_capture_windows)

ROOT = Path(__file__).resolve().parents[1]
TRAINABLE = EMPTY_LABELS | PRESENCE_LABELS


def knn_fold_metrics(table: FeatureTable, test_session: str) -> dict:
    """kNN baseline on the same session split, using its own 5 s features."""
    keep = [i for i, lab in enumerate(table.labels) if lab.lower() in TRAINABLE]
    labs = [table.labels[i] for i in keep]
    sess = [table.sessions[i] for i in keep]
    anch = [table.anchors[i] for i in keep]
    x = table.x[keep]
    tr = [i for i, s in enumerate(sess) if s != test_session]
    te = [i for i, s in enumerate(sess) if s == test_session]
    out = {"pres_true": [], "pres_pred": [], "pos_err": []}
    if not tr or not te:
        return out
    sub = FeatureTable(names=table.names, x=x[tr], labels=[labs[i] for i in tr],
                       sessions=[sess[i] for i in tr], anchors=[anch[i] for i in tr])
    knn = KnnFingerprint.fit(sub)
    for i in te:
        pred = knn.predict(x[i])
        out["pres_true"].append(label_is_presence(labs[i]))
        out["pres_pred"].append(bool(pred["presence"]))
        a = anch[i]
        if isinstance(a, dict) and "x" in a and pred.get("position"):
            p = pred["position"]
            out["pos_err"].append(float(np.hypot(p["x"] - a["x"], p["y"] - a["y"])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", nargs="+")
    ap.add_argument("--model-out", default=str(ROOT / "state" / "position-net.pt"))
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--quick", action="store_true",
                    help="2 members / 3 epochs — plumbing tests only")
    ap.add_argument("--room", default=str(ROOT / "state" / "room.json"))
    ap.add_argument("--baseline", default=str(ROOT / "state" / "baseline.json"))
    args = ap.parse_args()
    members_n = 2 if args.quick else args.members
    epochs = 3 if args.quick else args.epochs

    room = json.loads(Path(args.room).read_text()) if Path(args.room).exists() else {}
    geo = geometry_hash(room) if room else None
    baselines = load_baseline_arrays(args.baseline)
    windows, report = load_capture_windows(args.captures, baselines,
                                           current_geo_hash=geo)
    print(f"windows={len(windows)} sessions_used={report['sessions_used']}")
    for sid, why in report["sessions_skipped"].items():
        print(f"  skipped {sid}: {why}")
    if not windows:
        raise SystemExit("no usable windows; record labeled captures first")

    sessions = sorted({w.session_id for w in windows})
    node_ids = sorted({n for w in windows for n in w.nodes})
    anchor_pts = [w.xy for w in windows if w.xy is not None]
    xy_norm = XyNorm.fit(anchor_pts, room)
    knn_table = build_feature_table(args.captures)

    # ---- leave-one-session-out ----
    pres_true, pres_net, pres_maj, err_net, err_cent = [], [], [], [], []
    knn_pt, knn_pp, knn_err = [], [], []
    for sid in sessions:
        train_w = [w for w in windows if w.session_id != sid]
        test_w = [w for w in windows if w.session_id == sid]
        if not train_w or not test_w:
            continue
        if len({w.presence for w in train_w}) < 2:
            print(f"fold {sid}: train side lacks both classes — skipped")
            continue
        print(f"fold {sid}: train={len(train_w)} test={len(test_w)}")
        node_index = {n: i for i, n in enumerate(node_ids)}
        members = train_ensemble(train_w, node_ids, xy_norm,
                                 n_members=members_n, epochs=epochs, quiet=True)
        majority = int(np.mean([w.presence for w in train_w]) >= 0.5)
        tr_anchors = [w.xy for w in train_w if w.xy is not None]
        centroid = (float(np.mean([a[0] for a in tr_anchors])),
                    float(np.mean([a[1] for a in tr_anchors]))) if tr_anchors else None
        for w in test_w:
            pred = predict_window(members, w, node_index, xy_norm)
            if pred is None:
                continue
            pres_true.append(w.presence)
            pres_net.append(int(pred["presence_prob"] >= 0.5))
            pres_maj.append(majority)
            if w.xy is not None and centroid is not None:
                x, y = pred["xy_m"]
                err_net.append(float(np.hypot(x - w.xy[0], y - w.xy[1])))
                err_cent.append(float(np.hypot(centroid[0] - w.xy[0],
                                               centroid[1] - w.xy[1])))
        k = knn_fold_metrics(knn_table, sid)
        knn_pt += k["pres_true"]
        knn_pp += k["pres_pred"]
        knn_err += k["pos_err"]

    def acc(a, b):
        return float(np.mean(np.asarray(a) == np.asarray(b))) if a else float("nan")

    eval_report = {
        "protocol": "LOSO by session; presence=all windows; position=anchor windows",
        "windows": len(windows), "sessions": sessions, "node_ids": node_ids,
        "presence": {
            "n": len(pres_true),
            "net_acc": acc(pres_net, pres_true),
            "majority_acc": acc(pres_maj, pres_true),
            "knn_acc": acc(knn_pp, knn_pt),
        },
        "position": {
            "n": len(err_net),
            "net_median_m": float(np.median(err_net)) if err_net else float("nan"),
            "net_mean_m": float(np.mean(err_net)) if err_net else float("nan"),
            "centroid_median_m": float(np.median(err_cent)) if err_cent else float("nan"),
            "knn_median_m": float(np.median(knn_err)) if knn_err else float("nan"),
        },
    }
    eval_report["beats_baselines"] = beats_baselines(eval_report)
    print(json.dumps(eval_report, indent=2))
    if eval_report["beats_baselines"]:
        print("VERDICT: beats baselines — the server will serve this checkpoint.")
    else:
        print("VERDICT: does NOT beat baselines — the server will refuse it. "
              "Collect more labeled sessions and retrain.")

    # ---- final ensemble on all usable sessions ----
    members = train_ensemble(windows, node_ids, xy_norm,
                             n_members=members_n, epochs=epochs, quiet=False)
    node_index = {n: i for i, n in enumerate(node_ids)}
    emb = compute_embeddings(members, windows, node_index)
    save_checkpoint(args.model_out, members, node_ids, xy_norm, geo, eval_report,
                    emb, ood_threshold(emb),
                    meta={"created": time.time(),
                          "captures": [str(p) for p in args.captures],
                          "members": members_n, "epochs": epochs,
                          "quick": args.quick})
    print(f"wrote checkpoint: {args.model_out}")


if __name__ == "__main__":
    main()
