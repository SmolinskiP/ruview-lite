"""ruview-lite server: ingest (live UDP or replay) → pipeline → web UI.

Usage:
  .venv/bin/python src/server.py                      # live: UDP :5005
  .venv/bin/python src/server.py --replay FILE [--speed 8]

HTTP (default 127.0.0.1:8099):
  GET  /                → ui/index.html
  GET  /api/state       → current pipeline snapshot (same doc as WS pushes)
  GET  /api/room        → floor plan JSON (walls/AP/nodes, meters)
  PUT  /api/room        → save floor plan
  POST /api/calibrate   → {"duration_s": 60} start empty-room calibration
  GET  /api/recording   → current capture-session status
  POST /api/recording/start → {"label": "empty|walking|standing|anchor", ...}
  POST /api/recording/stop  → stop current capture session
  WS   /ws              → state snapshots at TICK_HZ
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
import uuid
from collections import deque
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csi import CSI_MAGIC_V2, HEADER_SIZE, HEADER_SIZE_V2, parse_udp_frame  # noqa: E402
from fingerprint import (  # noqa: E402
    KnnFingerprint,
    label_is_presence,
    stream_feature_dict,
    vectorize_feature_dict,
)
from pipeline import Pipeline  # noqa: E402
from replay import replay_forever  # noqa: E402
from windows import geometry_hash  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "ui"
STATE_DIR = ROOT / "state"
CAPTURE_DIR = ROOT / "data" / "captures"
MODEL_PATH = STATE_DIR / "fingerprint-model.json"
TICK_HZ = 5.0

DEFAULT_ROOM = {"width_m": 7.0, "height_m": 2.0, "walls": [],
                "ap": None, "nodes": []}


class FrameMonitor:
    """Small metadata-only ring buffer for the UI terminal."""

    def __init__(self, maxlen: int = 200):
        self.frames = deque(maxlen=maxlen)
        self.total = 0
        self.prev_amp: dict[int, np.ndarray] = {}
        self.activity: dict[int, float] = {}

    def record(self, datagram: bytes, node_id: int, rssi: int, iq: np.ndarray,
               extra: dict, addr=None) -> None:
        magic = int.from_bytes(datagram[:4], "little") if len(datagram) >= 4 else 0
        amp = np.abs(iq).astype(np.float32)
        phase = np.angle(iq).astype(np.float32)
        prev = self.prev_amp.get(node_id)
        amp_delta = None
        if prev is not None and len(prev) == len(amp):
            amp_delta = float(np.mean(np.abs(amp - prev)))
        self.prev_amp[node_id] = amp
        raw_activity = ((amp_delta or 0.0) / 4.0) + (float(amp.std()) / 20.0)
        raw_activity = float(np.clip(raw_activity, 0.0, 3.0))
        self.activity[node_id] = self.activity.get(node_id, 0.0) * 0.75 + raw_activity * 0.25
        bins = [float(chunk.mean()) for chunk in np.array_split(amp, 16)]
        self.total += 1
        self.frames.append({
            "t": time.time(),
            "seq": self.total,
            "node_id": node_id,
            "rssi": rssi,
            "subcarriers": len(iq),
            "size": len(datagram),
            "magic": f"0x{magic:08X}",
            "amp_mean": float(amp.mean()) if len(amp) else 0.0,
            "amp_std": float(amp.std()) if len(amp) else 0.0,
            "amp_min": float(amp.min()) if len(amp) else 0.0,
            "amp_max": float(amp.max()) if len(amp) else 0.0,
            "amp_delta": amp_delta,
            "phase_std": float(phase.std()) if len(phase) else 0.0,
            "amp_bins": bins,
            "csi_activity": self.activity[node_id],
            "tx_mac": extra.get("tx_mac"),
            "channel": extra.get("channel"),
            "src": f"{addr[0]}:{addr[1]}" if addr else None,
        })

    def snapshot(self) -> dict:
        return {"total": self.total, "frames": list(self.frames),
                "activity": {str(k): v for k, v in self.activity.items()}}


class CaptureRecorder:
    """Write labeled capture sessions for later ML/eval.

    A label belongs to the whole session, not to hand-picked individual frames:
    e.g. "empty", "walking", or "anchor" with an optional map coordinate.
    """

    def __init__(self, capture_dir: Path, room_path: Path,
                 baseline_path: Path | None = None):
        self.capture_dir = Path(capture_dir)
        self.room_path = Path(room_path)
        self.baseline_path = Path(baseline_path) if baseline_path else None
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.session: dict | None = None
        self.file = None
        self.frames = 0

    def status(self) -> dict:
        if self.session is None:
            return {"state": "idle"}
        return {
            "state": "recording",
            "session_id": self.session["session_id"],
            "label": self.session["label"],
            "path": str(self.session["path"]),
            "started": self.session["started"],
            "frames": self.frames,
            "anchor": self.session.get("anchor"),
            "note": self.session.get("note", ""),
        }

    def start(self, label: str, note: str = "", anchor: dict | None = None) -> dict:
        if self.session is not None:
            raise web.HTTPConflict(text="recording already active")
        label = (label or "").strip()
        if not label:
            raise web.HTTPBadRequest(text="label is required")
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-") or "session"
        session_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
        path = self.capture_dir / f"{session_id}-{safe_label}.jsonl"
        room = json.loads(self.room_path.read_text()) if self.room_path.exists() else DEFAULT_ROOM
        baseline_hash = None
        if self.baseline_path is not None and self.baseline_path.exists():
            baseline_hash = hashlib.sha1(self.baseline_path.read_bytes()).hexdigest()[:12]
        self.file = path.open("w", buffering=1)
        self.frames = 0
        self.session = {
            "session_id": session_id,
            "label": label,
            "note": note,
            "anchor": anchor,
            "started": time.time(),
            "path": path,
        }
        self._write({
            "type": "capture_start",
            "session_id": session_id,
            "timestamp": self.session["started"],
            "label": label,
            "note": note,
            "anchor": anchor,
            "room": room,
            "geometry_hash": geometry_hash(room) if room else None,
            "baseline_hash": baseline_hash,
        })
        return self.status()

    def stop(self) -> dict:
        if self.session is None:
            return {"state": "idle"}
        stopped = time.time()
        status = self.status()
        self._write({
            "type": "capture_stop",
            "session_id": self.session["session_id"],
            "timestamp": stopped,
            "duration_s": stopped - self.session["started"],
            "frames": self.frames,
        })
        assert self.file is not None
        self.file.close()
        self.file = None
        self.session = None
        return status | {"state": "stopped", "stopped": stopped}

    def record_frame(self, datagram: bytes, node_id: int, rssi: int, iq: np.ndarray,
                     extra: dict) -> None:
        if self.session is None or self.file is None:
            return
        magic = int.from_bytes(datagram[:4], "little") if len(datagram) >= 4 else 0
        header = HEADER_SIZE_V2 if magic == CSI_MAGIC_V2 else HEADER_SIZE
        iq_len = len(iq) * 2
        self.frames += 1
        self._write({
            "type": "raw_csi",
            "session_id": self.session["session_id"],
            "timestamp": time.time(),
            "label": self.session["label"],
            "anchor": self.session.get("anchor"),
            "node_id": node_id,
            "magic": f"0x{magic:08X}",
            "size": len(datagram),
            "rssi": rssi,
            "subcarriers": len(iq),
            "iq_hex": datagram[header:header + iq_len].hex(),
            "tx_mac": extra.get("tx_mac"),
            "channel": extra.get("channel"),
        })

    def _write(self, doc: dict) -> None:
        assert self.file is not None
        self.file.write(json.dumps(doc, separators=(",", ":")) + "\n")


class PositionModelRunner:
    """Hot-load a trained fingerprint model and run live single-person inference."""

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self.model: KnnFingerprint | None = None
        self.mtime: float | None = None
        self.error: str | None = None

    def _maybe_load(self) -> None:
        if not self.model_path.exists():
            self.model = None
            self.mtime = None
            self.error = None
            return
        mtime = self.model_path.stat().st_mtime
        if self.model is not None and self.mtime == mtime:
            return
        try:
            self.model = KnnFingerprint.from_dict(json.loads(self.model_path.read_text()))
            self.mtime = mtime
            self.error = None
        except Exception as exc:
            self.model = None
            self.error = str(exc)

    def infer(self, pipeline: Pipeline) -> dict:
        self._maybe_load()
        if self.error:
            return {"state": "unavailable", "unknown_reason": f"model load failed: {self.error}"}
        if self.model is None:
            return {"state": "unavailable", "unknown_reason": "no trained fingerprint model"}
        has_empty = any(not label_is_presence(lab) for lab in self.model.labels)
        has_anchor = any(isinstance(a, dict) and "x" in a and "y" in a
                         for a in self.model.anchors)
        if not has_empty or not has_anchor:
            return {
                "state": "unavailable",
                "unknown_reason": "model needs both empty captures and anchor captures",
                "model": self._model_info(),
            }

        meta = self.model.meta or {}
        win_s = float(meta.get("win_s", 5.0))
        bins = int(meta.get("bins", 8))
        min_frames = int(meta.get("min_frames", 4))
        k = int(meta.get("k", 5))
        now = time.monotonic()
        streams = {}
        for key, st in pipeline.streams.items():
            items = st.window_items(now, win_s)
            if items:
                streams[key] = items
        feats = stream_feature_dict(streams, bins=bins, min_frames=min_frames)
        if not feats:
            return {
                "state": "unknown",
                "unknown_reason": "not enough live CSI frames for model window",
                "model": self._model_info(),
            }
        x = vectorize_feature_dict(feats, self.model.names)
        pred = self.model.predict(x, k=k)
        if not pred.get("presence"):
            return {
                "state": "empty",
                "presence_score": pred.get("presence_score", 0.0),
                "confidence": pred.get("confidence", 0.0),
                "model": self._model_info(),
            }
        if pred.get("position") is None or pred.get("confidence", 0.0) < 0.35:
            return {
                "state": "unknown",
                "unknown_reason": "model sees occupancy but position confidence is too low",
                "presence_score": pred.get("presence_score", 0.0),
                "confidence": pred.get("confidence", 0.0),
                "model": self._model_info(),
            }
        return {
            "state": "single_person",
            "person": {
                "x": float(pred["position"]["x"]),
                "y": float(pred["position"]["y"]),
                "confidence": float(pred.get("confidence", 0.0)),
            },
            "presence_score": pred.get("presence_score", 0.0),
            "confidence": pred.get("confidence", 0.0),
            "supports_max_people": int(meta.get("supports_max_people", 1)),
            "model": self._model_info(),
        }

    def _model_info(self) -> dict:
        meta = (self.model.meta if self.model else {}) or {}
        return {
            "path": str(self.model_path),
            "created": meta.get("created"),
            "rows": meta.get("rows"),
            "sessions": meta.get("sessions"),
            "labels": meta.get("labels"),
        }


class UdpIngest(asyncio.DatagramProtocol):
    def __init__(self, pipeline: Pipeline, recorder: CaptureRecorder, monitor: FrameMonitor):
        self.pipeline = pipeline
        self.recorder = recorder
        self.monitor = monitor

    def datagram_received(self, data: bytes, addr) -> None:
        parsed = parse_udp_frame(data)
        if parsed is None:
            return
        node_id, rssi, iq, extra = parsed
        self.monitor.record(data, node_id, rssi, iq, extra, addr)
        self.recorder.record_frame(data, node_id, rssi, iq, extra)
        self.pipeline.feed(node_id, np.abs(iq).astype(np.float32),
                           rssi=rssi, **extra)


async def make_app(pipeline: Pipeline, recorder: CaptureRecorder,
                   monitor: FrameMonitor, position_model: PositionModelRunner) -> web.Application:
    app = web.Application()
    app["pipeline"] = pipeline
    app["recorder"] = recorder
    app["monitor"] = monitor
    app["position_model"] = position_model
    app["ws_clients"] = set()
    room_path = STATE_DIR / "room.json"

    async def json_body(req) -> dict:
        if not req.can_read_body:
            return {}
        try:
            return await req.json()
        except Exception:
            text = await req.text()
            return json.loads(text) if text.strip() else {}

    async def index(_req):
        return web.FileResponse(UI_DIR / "index.html")

    async def get_state(_req):
        return web.json_response(snapshot_doc(app))

    async def get_room(_req):
        if room_path.exists():
            return web.json_response(json.loads(room_path.read_text()))
        return web.json_response(DEFAULT_ROOM)

    async def put_room(req):
        doc = await json_body(req)
        new_hash = geometry_hash(doc)
        invalidated = 0
        for cap in sorted(CAPTURE_DIR.glob("*.jsonl")):
            try:
                first = json.loads(cap.read_text().split("\n", 1)[0])
            except Exception:
                continue
            if first.get("type") != "capture_start":
                continue
            old = first.get("geometry_hash")
            if old is None and isinstance(first.get("room"), dict):
                old = geometry_hash(first["room"])
            if old is not None and old != new_hash:
                invalidated += 1
        room_path.write_text(json.dumps(doc, indent=1))
        return web.json_response({"ok": True, "invalidated_sessions": invalidated})

    async def post_calibrate(req):
        body = await json_body(req)
        pipeline.start_calibration(float(body.get("duration_s", 60)))
        return web.json_response({"ok": True})

    async def get_recording(_req):
        return web.json_response(recorder.status())

    async def get_frames(_req):
        return web.json_response(monitor.snapshot())

    async def post_recording_start(req):
        body = await json_body(req)
        status = recorder.start(
            label=str(body.get("label", "")).strip(),
            note=str(body.get("note", "")).strip(),
            anchor=body.get("anchor"),
        )
        return web.json_response(status)

    async def post_recording_stop(_req):
        return web.json_response(recorder.stop())

    async def ws_handler(req):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(req)
        app["ws_clients"].add(ws)
        try:
            async for msg in ws:
                if msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            app["ws_clients"].discard(ws)
        return ws

    app.router.add_get("/", index)
    app.router.add_get("/api/state", get_state)
    app.router.add_get("/api/room", get_room)
    app.router.add_put("/api/room", put_room)
    app.router.add_post("/api/calibrate", post_calibrate)
    app.router.add_get("/api/recording", get_recording)
    app.router.add_get("/api/frames", get_frames)
    app.router.add_post("/api/recording/start", post_recording_start)
    app.router.add_post("/api/recording/stop", post_recording_stop)
    app.router.add_get("/ws", ws_handler)
    app.router.add_static("/ui", UI_DIR)
    return app


async def ticker(app: web.Application) -> None:
    while True:
        await asyncio.sleep(1.0 / TICK_HZ)
        doc = snapshot_doc(app)
        snap = json.dumps(doc)
        dead = []
        for ws in app["ws_clients"]:
            try:
                await ws.send_str(snap)
            except Exception:
                dead.append(ws)
        for ws in dead:
            app["ws_clients"].discard(ws)


def snapshot_doc(app: web.Application) -> dict:
    pipeline: Pipeline = app["pipeline"]
    recorder: CaptureRecorder = app["recorder"]
    monitor: FrameMonitor = app["monitor"]
    position_model: PositionModelRunner = app["position_model"]
    doc = pipeline.snapshot()
    doc["recording"] = recorder.status()
    doc["frame_monitor"] = monitor.snapshot()
    doc["position"] = position_model.infer(pipeline)
    return doc


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", help="replay a .csi.jsonl recording instead of live UDP")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor")
    ap.add_argument("--http", default="127.0.0.1:8099")
    ap.add_argument("--udp-port", type=int, default=5005)
    args = ap.parse_args()

    source = "replay" if args.replay else "live"
    pipeline = Pipeline(STATE_DIR, source=source)
    room_path = STATE_DIR / "room.json"
    recorder = CaptureRecorder(CAPTURE_DIR, room_path, STATE_DIR / "baseline.json")
    monitor = FrameMonitor()
    position_model = PositionModelRunner(MODEL_PATH)
    app = await make_app(pipeline, recorder, monitor, position_model)

    if args.replay:
        asyncio.create_task(replay_forever(args.replay, pipeline, args.speed))
    else:
        loop = asyncio.get_running_loop()
        await loop.create_datagram_endpoint(
            lambda: UdpIngest(pipeline, recorder, monitor),
            local_addr=("0.0.0.0", args.udp_port))
        print(f"live CSI UDP listener on 0.0.0.0:{args.udp_port}")

    asyncio.create_task(ticker(app))

    host, port = args.http.rsplit(":", 1)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, host, int(port)).start()
    print(f"ruview-lite [{source}] on http://{args.http}/")
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
