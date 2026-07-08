import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import CsiNet, collate  # noqa: E402
from windows import Window  # noqa: E402


def _win(session, presence, xy, node_ids, seed=0):
    rng = np.random.default_rng(seed)
    nodes = {n: (rng.normal(1, 0.1, (2, 64, 64)).astype(np.float32),
                 rng.uniform(0, 1, 4).astype(np.float32)) for n in node_ids}
    return Window(session_id=session, label="anchor" if xy else "empty",
                  presence=presence, xy=xy, nodes=nodes)


def test_forward_shapes():
    node_ids = [1, 2, 3]
    net = CsiNet(node_ids)
    node_index = {n: i for i, n in enumerate(node_ids)}
    batch = [_win("s1", 1, (2.0, 1.0), [1, 2, 3], seed=1),
             _win("s2", 0, None, [1, 3], seed=2),        # node 2 missing
             _win("s3", 1, None, [2], seed=3)]
    b = collate(batch, node_index)
    assert b["images"].shape == (3, 3, 2, 64, 64)
    # slots are per-window, ordered by node_index; padding at the tail
    assert b["mask"].tolist() == [[True, True, True],
                                  [True, True, False],
                                  [True, False, False]]
    assert b["node_idx"][1].tolist()[:2] == [0, 2]   # nodes 1 and 3
    assert b["xy_mask"].tolist() == [True, False, False]
    pres, pos, emb = net(b["images"], b["scalars"], b["node_idx"], b["mask"])
    assert pres.shape == (3, 2) and pos.shape == (3, 3) and emb.shape == (3, 96)
    # unknown node ids are dropped by collate
    b2 = collate([_win("s4", 1, None, [1, 99], seed=4)], node_index)
    assert b2["mask"].sum() == 1


from model import XyNorm, augment_batch, loss_fn, train_ensemble  # noqa: E402


def test_loss_masking():
    pres = torch.tensor([[2.0, -2.0], [-2.0, 2.0]])
    pos = torch.tensor([[0.5, 0.5, 0.0], [0.2, 0.2, 0.0]])
    y = torch.tensor([0, 1])
    xy = torch.tensor([[float("nan"), float("nan")], [0.2, 0.2]])
    m = torch.tensor([False, True])
    l_all = loss_fn(pres, pos, y, xy, m)
    assert torch.isfinite(l_all), "NaN xy on masked rows must not poison the loss"
    l_nopos = loss_fn(pres, pos, y, xy, torch.tensor([False, False]))
    assert torch.isfinite(l_nopos) and l_nopos <= l_all + 1e-6


def test_xynorm_roundtrip():
    norm = XyNorm.fit([(0.0, 0.0), (7.0, 2.0)], room={"ap": {"x": 3.0, "y": 1.0},
                                                      "nodes": []})
    a = norm.to_norm((3.5, 1.0))
    back = norm.to_m(a)
    assert abs(back[0] - 3.5) < 1e-6 and abs(back[1] - 1.0) < 1e-6
    norm2 = XyNorm.from_dict(norm.to_dict())
    assert norm2.to_dict() == norm.to_dict()


def test_augment_never_drops_last_node():
    node_index = {1: 0}
    b = collate([_win("s", 1, None, [1], seed=5)], node_index)
    torch.manual_seed(0)
    for _ in range(20):
        bt = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
        out = augment_batch(bt, p_node_drop=0.99)
        assert out["mask"].any(), "augmentation must never mask out every node"


def test_train_ensemble_smoke():
    torch.manual_seed(0)
    wins = ([_win(f"e{i}", 0, None, [1, 2], seed=i) for i in range(8)] +
            [_win(f"a{i}", 1, (2.0, 1.0), [1, 2], seed=100 + i) for i in range(8)])
    xy_norm = XyNorm.fit([(2.0, 1.0)], room={"ap": {"x": 0, "y": 0}, "nodes": []})
    members = train_ensemble(wins, node_ids=[1, 2], xy_norm=xy_norm,
                             n_members=2, epochs=3, batch_size=4, quiet=True)
    assert len(members) == 2
    assert all(isinstance(m, CsiNet) for m in members)


from model import (compute_embeddings, load_checkpoint, ood_threshold,  # noqa: E402
                   predict_window, save_checkpoint)


def test_checkpoint_roundtrip(tmp=Path(__file__).parent / "_ckpt_tmp.pt"):
    torch.manual_seed(0)
    node_ids = [1, 2]
    node_index = {1: 0, 2: 1}
    wins = ([_win(f"e{i}", 0, None, [1, 2], seed=i) for i in range(4)] +
            [_win(f"a{i}", 1, (2.0, 1.0), [1, 2], seed=50 + i) for i in range(4)])
    xy_norm = XyNorm.fit([(2.0, 1.0)], room={"ap": {"x": 0, "y": 0}, "nodes": []})
    members = train_ensemble(wins, node_ids, xy_norm, n_members=2, epochs=2,
                             batch_size=4, quiet=True)
    emb = compute_embeddings(members, wins, node_index)
    assert emb.shape == (8, 96)
    p95 = ood_threshold(emb)
    assert p95 > 0
    report = {"beats_baselines": False, "note": "synthetic smoke"}
    save_checkpoint(tmp, members, node_ids, xy_norm, "abc123def456", report, emb, p95)
    ck = load_checkpoint(tmp)
    assert ck["geometry_hash"] == "abc123def456" and ck["eval"] == report
    pred1 = predict_window(members, wins[0], node_index, xy_norm, emb, p95)
    pred2 = predict_window(ck["members"], wins[0], ck["node_index"], ck["xy_norm"],
                           ck["train_embeddings"], ck["ood_p95"])
    assert abs(pred1["presence_prob"] - pred2["presence_prob"]) < 1e-5
    assert abs(pred1["xy_m"][0] - pred2["xy_m"][0]) < 1e-4
    assert pred1["sigma_m"] > 0 and pred1["n_nodes_used"] == 2
    # window with only unknown nodes -> None
    assert predict_window(members, _win("x", 1, None, [99], seed=9),
                          node_index, xy_norm, emb, p95) is None
    tmp.unlink()


from model import beats_baselines  # noqa: E402


def test_beats_baselines():
    good = {"presence": {"net_acc": 0.95, "majority_acc": 0.60, "knn_acc": 0.80},
            "position": {"net_median_m": 0.8, "centroid_median_m": 2.0,
                         "knn_median_m": 1.5}}
    assert beats_baselines(good) is True
    tie = {"presence": {"net_acc": 0.60, "majority_acc": 0.60},
           "position": {"net_median_m": 0.8, "centroid_median_m": 2.0,
                        "knn_median_m": 1.5}}
    assert beats_baselines(tie) is False
    worse_pos = {"presence": {"net_acc": 0.95, "majority_acc": 0.60},
                 "position": {"net_median_m": 1.6, "centroid_median_m": 2.0,
                              "knn_median_m": 1.5}}
    assert beats_baselines(worse_pos) is False
    nan_pos = {"presence": {"net_acc": 0.95, "majority_acc": 0.60},
               "position": {"net_median_m": float("nan"), "centroid_median_m": 2.0,
                            "knn_median_m": 1.5}}
    assert beats_baselines(nan_pos) is False, "NaN medians must not pass the gate"
    assert beats_baselines(None) is False
    assert beats_baselines({}) is False


if __name__ == "__main__":
    torch.manual_seed(0)
    test_forward_shapes()
    print("test_forward_shapes: OK")
    test_loss_masking()
    print("test_loss_masking: OK")
    test_xynorm_roundtrip()
    print("test_xynorm_roundtrip: OK")
    test_augment_never_drops_last_node()
    print("test_augment_never_drops_last_node: OK")
    test_train_ensemble_smoke()
    print("test_train_ensemble_smoke: OK")
    test_checkpoint_roundtrip()
    print("test_checkpoint_roundtrip: OK")
    test_beats_baselines()
    print("test_beats_baselines: OK")
