"""Synthetic capture files for plumbing tests ONLY (README rule 1: these
never leave tests/, never train a served model, never support a quality claim)."""
import json

import numpy as np

DEFAULT_ROOM = {"walls": [], "ap": {"x": 6.0, "y": 1.0},
                "nodes": [{"id": 1, "x": 1.0, "y": 1.0},
                          {"id": 2, "x": 3.0, "y": 0.5},
                          {"id": 3, "x": 5.0, "y": 1.5}]}


def make_capture(path, label, anchor, node_ids, n_frames=120, rate_hz=15.0,
                 seed=0, room=None, amp_shift=0.0):
    rng = np.random.default_rng(seed)
    room = room if room is not None else DEFAULT_ROOM
    sid = f"synthetic-{label}-{seed}"
    t0 = 1_700_000_000.0
    with open(path, "w") as f:
        f.write(json.dumps({"type": "capture_start", "session_id": sid,
                            "timestamp": t0, "label": label, "note": "",
                            "anchor": anchor, "room": room}) + "\n")
        for i in range(n_frames):
            t = t0 + i / rate_hz + rng.uniform(0, 0.01)
            for node in node_ids:
                sc = np.arange(64)
                base = 20 + 8 * np.sin(sc / 9.0 + node) + amp_shift * node
                amp = np.clip(base + rng.normal(0, 1.5, 64), 1, 127)
                iq = np.zeros(128, dtype=np.int8)
                iq[1::2] = amp.astype(np.int8)          # real part = amplitude
                f.write(json.dumps({
                    "type": "raw_csi", "session_id": sid, "timestamp": t,
                    "label": label, "anchor": anchor, "node_id": node,
                    "magic": "0xC5110001", "size": 148,
                    "rssi": int(-55 - node - rng.integers(0, 4)),
                    "subcarriers": 64, "iq_hex": iq.tobytes().hex(),
                    "tx_mac": None, "channel": None}) + "\n")
    return sid
