import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from windows import (TIME_STEPS, Z_CLIP, Window, build_node_image,  # noqa: E402
                     build_node_scalars, geometry_hash, load_baseline_arrays,
                     load_capture_windows, presence_label)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import make_capture  # noqa: E402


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


def test_build_node_image():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 4, 30))
    amp = rng.uniform(10, 40, (30, 64)).astype(np.float32)
    base = (np.full(64, 1.0, np.float32), np.full(64, 0.05, np.float32))
    img = build_node_image(t, amp, base)
    assert img.shape == (2, TIME_STEPS, 64) and img.dtype == np.float32
    assert np.all(np.isfinite(img))
    assert np.abs(img[1]).max() <= Z_CLIP + 1e-6
    # channel 1 is gain-normalized: every time-row means ~1
    assert np.allclose(img[0].mean(axis=1), 1.0, atol=0.05)
    # no baseline -> z channel all zeros
    img2 = build_node_image(t, amp, None)
    assert np.all(img2[1] == 0.0)
    # wider ESP-IDF buffers (128/190/192 = extra CSI sections) slice to the
    # LLTF section and give the same image as the plain 64-SC frames
    for width in (128, 190, 192):
        extra = rng.uniform(10, 40, (30, width - 64)).astype(np.float32)
        amp_wide = np.concatenate([amp, extra], axis=1)
        base_wide = (np.concatenate([base[0], np.ones(width - 64, np.float32)]),
                     np.concatenate([base[1], np.full(width - 64, 0.05, np.float32)]))
        img3 = build_node_image(t, amp_wide, base_wide)
        assert img3.shape == (2, TIME_STEPS, 64)
        assert np.allclose(img3, img, atol=1e-6), f"width {width} must equal LLTF slice"
    # narrower than LLTF is a caller error
    try:
        build_node_image(t, amp[:, :32], None)
        raise AssertionError("must reject <64-SC frames")
    except ValueError:
        pass


def test_build_node_scalars():
    s = build_node_scalars(40, [-60, -62, -58], True)
    assert s.shape == (4,) and s.dtype == np.float32
    assert s[0] == 0.5          # 40 frames / (20 Hz * 4 s)
    assert s[3] == 1.0
    s2 = build_node_scalars(200, [], False)
    assert s2[0] == 1.0 and s2[1] == 0.0 and s2[2] == 0.0 and s2[3] == 0.0


def test_load_capture_windows(tmpdir=Path(__file__).parent):
    p_empty = tmpdir / "_fx_empty.jsonl"
    p_anchor = tmpdir / "_fx_anchor.jsonl"
    p_debug = tmpdir / "_fx_debug.jsonl"
    make_capture(p_empty, "empty", None, [1, 2, 3], seed=1)
    make_capture(p_anchor, "anchor", {"x": 2.0, "y": 1.0}, [1, 2, 3], seed=2, amp_shift=3.0)
    make_capture(p_debug, "debug", None, [1], seed=3)
    wins, report = load_capture_windows([p_empty, p_anchor, p_debug], baselines={})
    assert any(w.presence == 0 for w in wins) and any(w.presence == 1 for w in wins)
    assert all(isinstance(w, Window) for w in wins)
    # debug session excluded from training
    assert not any("debug" in w.session_id for w in wins)
    assert any("debug" in sid for sid in report["sessions_skipped"])
    w = next(w for w in wins if w.presence == 1)
    assert w.xy == (2.0, 1.0)
    img, sca = w.nodes[1]
    assert img.shape == (2, 64, 64) and sca.shape == (4,)
    # geometry filter: a different current hash skips everything
    wins2, report2 = load_capture_windows([p_empty], baselines={},
                                          current_geo_hash="deadbeef0000")
    assert wins2 == [] and len(report2["sessions_skipped"]) == 1
    for p in (p_empty, p_anchor, p_debug):
        p.unlink()


if __name__ == "__main__":
    test_presence_label()
    print("test_presence_label: OK")
    test_geometry_hash()
    print("test_geometry_hash: OK")
    test_load_baseline_arrays()
    print("test_load_baseline_arrays: OK")
    test_build_node_image()
    print("test_build_node_image: OK")
    test_build_node_scalars()
    print("test_build_node_scalars: OK")
    test_load_capture_windows()
    print("test_load_capture_windows: OK")
