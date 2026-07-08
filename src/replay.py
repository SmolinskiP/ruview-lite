"""Replay a .csi.jsonl recording into the pipeline at recorded pace.

Loops forever (wraps around at EOF) so the UI always has data to show.
Everything fed through here is tagged source="replay" by the pipeline.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np

from csi import decode_iq
from pipeline import Pipeline


async def replay_forever(path: str | Path, pipeline: Pipeline,
                         speed: float = 1.0) -> None:
    path = Path(path)
    while True:
        prev_t = None
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("type") != "raw_csi" or "iq_hex" not in r:
                    continue
                t = float(r["timestamp"])
                if prev_t is not None:
                    dt = max(0.0, min(1.0, (t - prev_t))) / speed
                    if dt > 0:
                        await asyncio.sleep(dt)
                prev_t = t
                iq = decode_iq(bytes.fromhex(r["iq_hex"]))
                pipeline.feed(int(r["node_id"]), np.abs(iq).astype(np.float32))
        await asyncio.sleep(1.0)  # brief gap before wrapping around
