"""Gate + live-window plumbing for NeuralPositionRunner, on a synthetic
checkpoint. Never a quality claim."""
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import (XyNorm, compute_embeddings, ood_threshold, save_checkpoint,  # noqa: E402
                   train_ensemble)
from pipeline import Pipeline  # noqa: E402
from server import NeuralPositionRunner  # noqa: E402
from windows import Window, geometry_hash  # noqa: E402

ROOM = {"walls": [], "ap": {"x": 6.0, "y": 1.0},
        "nodes": [{"id": 1, "x": 1.0, "y": 1.0}, {"id": 2, "x": 3.0, "y": 0.5}]}


def _make_ckpt(path, beats: bool, geo: str):
    rng = np.random.default_rng(0)
    wins = []
    for i in range(8):
        nodes = {n: (rng.normal(1, 0.1, (2, 64, 64)).astype(np.float32),
                     rng.uniform(0, 1, 4).astype(np.float32)) for n in (1, 2)}
        wins.append(Window(f"s{i}", "anchor" if i % 2 else "empty", i % 2,
                           (2.0, 1.0) if i % 2 else None, nodes))
    xy_norm = XyNorm.fit([(2.0, 1.0)], ROOM)
    members = train_ensemble(wins, [1, 2], xy_norm, n_members=2, epochs=2,
                             batch_size=4, quiet=True)
    ev = {"presence": {"net_acc": 0.9 if beats else 0.5, "majority_acc": 0.5},
          "position": {"net_median_m": 0.5 if beats else 3.0,
                       "centroid_median_m": 2.0, "knn_median_m": 1.5}}
    emb = compute_embeddings(members, wins, {1: 0, 2: 1})
    save_checkpoint(path, members, [1, 2], xy_norm, geo, ev, emb, ood_threshold(emb))


def test_gate_and_live_window(tmpdir=Path(__file__).parent):
    torch.manual_seed(0)
    ckpt = tmpdir / "_runner_ckpt.pt"
    geo = geometry_hash(ROOM)

    # no file -> unavailable
    r = NeuralPositionRunner(tmpdir / "_missing.pt")
    out = r.infer(None, ROOM)
    assert out["state"] == "unavailable"

    # failing eval -> unavailable, reason mentions baselines
    _make_ckpt(ckpt, beats=False, geo=geo)
    r = NeuralPositionRunner(ckpt)
    out = r.infer(None, ROOM)
    assert out["state"] == "unavailable" and "baseline" in out["unknown_reason"].lower()

    # passing eval but geometry moved -> unavailable
    _make_ckpt(ckpt, beats=True, geo="000000000000")
    r = NeuralPositionRunner(ckpt)
    out = r.infer(None, ROOM)
    assert out["state"] == "unavailable" and "geometry" in out["unknown_reason"].lower()

    # passing eval + matching geometry + live frames -> a real model state
    _make_ckpt(ckpt, beats=True, geo=geo)
    r = NeuralPositionRunner(ckpt)
    state_tmp = tmpdir / "_state_tmp2"
    p = Pipeline(state_tmp, source="live")
    rng = np.random.default_rng(1)
    for _ in range(120):
        for n in (1, 2):
            p.feed(n, rng.uniform(10, 40, 64).astype(np.float32), rssi=-60)
    out = r.infer(p, ROOM)
    assert out["state"] in {"empty", "unknown", "single_person"}, out
    assert out["model"]["beats_baselines"] is True
    ckpt.unlink()
    shutil.rmtree(state_tmp, ignore_errors=True)


if __name__ == "__main__":
    test_gate_and_live_window()
    print("test_gate_and_live_window: OK")
