"""Fingerprint pipeline tests. Run: .venv/bin/python tests/test_fingerprint.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fingerprint import KnnFingerprint, build_feature_table  # noqa: E402


def iq_hex(offset: int, n_sc: int = 16) -> str:
    vals = []
    for i in range(n_sc):
        imag = (i + offset) % 50
        real = (30 + offset - i) % 50
        vals.extend([imag, real])
    return bytes(vals).hex()


def write_capture(path: Path, session: str, label: str, node: int, offset: int,
                  anchor=None) -> None:
    with path.open("w") as f:
        f.write(json.dumps({
            "type": "capture_start",
            "session_id": session,
            "timestamp": 1000.0,
            "label": label,
            "anchor": anchor,
        }) + "\n")
        for i in range(8):
            f.write(json.dumps({
                "type": "raw_csi",
                "session_id": session,
                "timestamp": 1000.0 + i * 0.25,
                "label": label,
                "anchor": anchor,
                "node_id": node,
                "rssi": -50,
                "subcarriers": 16,
                "iq_hex": iq_hex(offset + i),
            }) + "\n")


def test_feature_table_and_knn():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        empty = root / "empty.jsonl"
        anchor = root / "anchor.jsonl"
        write_capture(empty, "s-empty", "empty", 1, 1)
        write_capture(anchor, "s-anchor", "anchor", 1, 20, {"x": 2.0, "y": 3.0})

        table = build_feature_table([empty, anchor], win_s=2.0, bins=4)
        assert table.x.shape[0] == 2
        assert table.x.shape[1] > 0
        assert set(table.labels) == {"empty", "anchor"}

        model = KnnFingerprint.fit(table)
        anchor_idx = table.labels.index("anchor")
        pred = model.predict(table.x[anchor_idx], k=1)
        assert pred["presence"] is True
        assert pred["position"] == {"x": 2.0, "y": 3.0}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: OK")
