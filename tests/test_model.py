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


if __name__ == "__main__":
    torch.manual_seed(0)
    test_forward_shapes()
    print("test_forward_shapes: OK")
