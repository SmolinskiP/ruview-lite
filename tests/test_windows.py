import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from windows import geometry_hash, load_baseline_arrays, presence_label  # noqa: E402


def test_presence_label():
    assert presence_label("empty") == 0
    assert presence_label("EMPTY") == 0
    assert presence_label("anchor") == 1
    assert presence_label("walking") == 1
    assert presence_label("standing") == 1
    assert presence_label("debug") is None
    assert presence_label("") is None


def test_geometry_hash():
    room = {"walls": [{"x1": 0, "y1": 0, "x2": 7, "y2": 0}],
            "ap": {"x": 29.0, "y": -21.0},
            "nodes": [{"id": 1, "x": 5.25, "y": 1.5}, {"id": 2, "x": 1.25, "y": 0.25}]}
    h = geometry_hash(room)
    assert isinstance(h, str) and len(h) == 12
    # walls don't matter
    room2 = dict(room, walls=[])
    assert geometry_hash(room2) == h
    # node order doesn't matter
    room3 = dict(room, nodes=list(reversed(room["nodes"])))
    assert geometry_hash(room3) == h
    # sub-0.05 m jitter doesn't matter (rounding to 0.1 m)
    room4 = dict(room, ap={"x": 29.04, "y": -21.04})
    assert geometry_hash(room4) == h
    # a real move does
    room5 = dict(room, ap={"x": 30.0, "y": -21.0})
    assert geometry_hash(room5) != h
    # planned ghost nodes are ignored
    room6 = dict(room, nodes=room["nodes"] + [{"id": 9, "x": 0.0, "y": 0.0, "planned": True}])
    assert geometry_hash(room6) == h


def test_load_baseline_arrays(tmp=Path(__file__).parent / "_baseline_tmp.json"):
    doc = {"meta": {}, "streams": {"1:64": {
        "mean": [1.0] * 64, "std": [0.1] * 64, "mask": [1] * 64, "n_frames": 100}}}
    tmp.write_text(json.dumps(doc))
    b = load_baseline_arrays(tmp)
    assert (1, 64) in b
    mean, std = b[(1, 64)]
    assert mean.shape == (64,) and std.shape == (64,)
    tmp.unlink()


if __name__ == "__main__":
    test_presence_label()
    print("test_presence_label: OK")
    test_geometry_hash()
    print("test_geometry_hash: OK")
    test_load_baseline_arrays()
    print("test_load_baseline_arrays: OK")
