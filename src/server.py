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
from model import beats_baselines, load_checkpoint, predict_window  # noqa: E402
from pipeline import Pipeline  # noqa: E402
from replay import replay_forever  # noqa: E402
from windows import (MIN_FRAMES, WIN_S, Window, build_node_image,  # noqa: E402
                     build_node_scalars, EMPTY_LABELS, geometry_hash,
                     PRESENCE_LABELS)

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "ui"
STATE_DIR = ROOT / "state"
CAPTURE_DIR = ROOT / "data" / "captures"
MODEL_PATH = STATE_DIR / "position-net.pt"
TRAIN_SCRIPT = ROOT / "analysis" / "04_train_net.py"
TICK_HZ = 5.0

DEFAULT_ROOM = {"width_m": 7.0, "height_m": 2.0, "walls": [],
                "ap": None, "nodes": []}
TRAINABLE_LABELS = EMPTY_LABELS | PRESENCE_LABELS


def _capture_start_doc(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            return doc if isinstance(doc, dict) else {}
    return {}


def _capture_frame_count(path: Path) -> int:
    frames = 0
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if '"type": "raw_csi"' in line or '"type":"raw_csi"' in line:
                frames += 1
    return frames


def capture_manifest(capture_dir: Path, current_room: dict | None) -> list[dict]:
    """Return local capture files with enough provenance for the training UI."""
    capture_dir = Path(capture_dir)
    current_geo = geometry_hash(current_room) if current_room else None
    rows = []
    for path in sorted(capture_dir.glob("*.jsonl"),
                       key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            first = _capture_start_doc(path)
            stat = path.stat()
        except Exception as exc:
            rows.append({"name": path.name, "path": str(path), "label": "unknown",
                         "frames": 0, "bytes": 0, "started": None,
                         "usable_for_training": False,
                         "skip_reason": f"cannot read capture: {exc}"})
            continue
        label = str(first.get("label") or "").strip().lower()
        old_geo = first.get("geometry_hash")
        if old_geo is None and isinstance(first.get("room"), dict):
            old_geo = geometry_hash(first["room"])
        skip = None
        if label not in TRAINABLE_LABELS:
            skip = f"untrainable label {label!r}"
        elif current_geo and old_geo and old_geo != current_geo:
            skip = "geometry mismatch; re-record under the current map"
        elif label == "anchor":
            anchor = first.get("anchor")
            if not (isinstance(anchor, dict) and "x" in anchor and "y" in anchor):
                skip = "anchor capture has no map coordinate"
        rows.append({
            "name": path.name,
            "path": str(path),
            "session_id": first.get("session_id"),
            "label": label or "unknown",
            "note": first.get("note") or "",
            "anchor": first.get("anchor"),
            "geometry_hash": old_geo,
            "current_geometry_hash": current_geo,
            "baseline_hash": first.get("baseline_hash"),
            "started": first.get("timestamp"),
            "mtime": stat.st_mtime,
            "bytes": stat.st_size,
            "frames": _capture_frame_count(path),
            "usable_for_training": skip is None,
            "skip_reason": skip,
        })
    return rows


def delete_capture_file(capture_dir: Path, name: str,
                        active_path: Path | None = None) -> dict:
    """Delete one capture by basename; never follows user-supplied paths."""
    if not name or Path(name).name != name or not name.endswith(".jsonl"):
        raise ValueError("invalid capture name")
    target = (Path(capture_dir) / name).resolve()
    root = Path(capture_dir).resolve()
    if root not in target.parents:
        raise ValueError("capture path escapes capture directory")
    if active_path is not None and target == Path(active_path).resolve():
        raise ValueError("cannot delete the active recording")
    if not target.exists():
        raise FileNotFoundError(name)
    target.unlink()
    return {"deleted": name}


class TrainingJob:
    """One background training process at a time."""

    def __init__(self, root: Path = ROOT, python: str = sys.executable,
                 script: Path = TRAIN_SCRIPT, model_out: Path = MODEL_PATH,
                 extra_args: list[str] | None = None):
        self.root = Path(root)
        self.python = str(python)
        self.script = Path(script)
        self.model_out = Path(model_out)
        self.extra_args = list(extra_args or [])
        self.process = None
        self.started: float | None = None
        self.ended: float | None = None
        self.returncode: int | None = None
        self.output = ""
        self.captures: list[str] = []

    def status(self) -> dict:
        if self.process is not None and self.returncode is None:
            state = "running"
        elif self.returncode == 0:
            state = "succeeded"
        elif self.returncode is None:
            state = "idle"
        else:
            state = "failed"
        return {
            "state": state,
            "started": self.started,
            "ended": self.ended,
            "returncode": self.returncode,
            "captures": self.captures,
            "model_out": str(self.model_out),
            "output": self.output[-12000:],
        }

    async def start(self, captures: list[Path]) -> dict:
        if self.process is not None and self.returncode is None:
            raise ValueError("training already running")
        if not captures:
            raise ValueError("no captures found")
        self.started = time.time()
        self.ended = None
        self.returncode = None
        self.output = ""
        self.captures = [str(Path(p)) for p in captures]
        cmd = [self.python, str(self.script), *self.captures,
               "--model-out", str(self.model_out), *self.extra_args]
        self.process = await asyncio.create_subprocess_exec(
            *cmd, cwd=str(self.root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT)
        asyncio.create_task(self._watch())
        return self.status()

    async def _watch(self) -> None:
        assert self.process is not None
        out, _ = await self.process.communicate()
        self.returncode = self.process.returncode
        self.ended = time.time()
        self.output = out.decode("utf-8", errors="replace") if out else ""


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


class NeuralPositionRunner:
    """Serve the trained position ensemble — only if its stored evaluation
    beats the dumb baselines (README rule 3) and the room geometry still
    matches the one it was trained under."""

    P_EMPTY = 0.3
    P_OCCUPIED = 0.7
    SIGMA_MAX_M = 1.5

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self.ckpt: dict | None = None
        self.mtime: float | None = None
        self.error: str | None = None

    def _maybe_load(self) -> None:
        if not self.model_path.exists():
            self.ckpt, self.mtime, self.error = None, None, None
            return
        mtime = self.model_path.stat().st_mtime
        if self.ckpt is not None and self.mtime == mtime:
            return
        try:
            self.ckpt = load_checkpoint(self.model_path)
            self.mtime, self.error = mtime, None
        except Exception as exc:
            self.ckpt, self.error = None, str(exc)

    def _model_info(self) -> dict | None:
        if self.ckpt is None:
            return None
        ev = self.ckpt.get("eval") or {}
        return {"path": str(self.model_path),
                "created": (self.ckpt.get("meta") or {}).get("created"),
                "beats_baselines": beats_baselines(ev),
                "eval_summary": {"presence": ev.get("presence"),
                                 "position": ev.get("position")},
                "geometry_hash": self.ckpt.get("geometry_hash")}

    def _live_window(self, pipeline: Pipeline) -> Window | None:
        baselines = pipeline.baselines  # {(node, n_sc): RoomBaseline}
        now = time.monotonic()
        per_node: dict[int, tuple] = {}
        for (node, n_sc), st in pipeline.streams.items():
            if n_sc < 64:  # windows.N_SC — LLTF section is the model input
                continue
            items = st.window_items(now, WIN_S)
            if len(items) < MIN_FRAMES:
                continue
            prev = per_node.get(node)
            if prev is None or len(items) > len(prev[0]):
                base = baselines.get((node, n_sc))
                per_node[node] = (items, (base.mean.astype(np.float32),
                                          base.std.astype(np.float32))
                                  if base is not None else None)
        nodes = {}
        for node, (items, base) in per_node.items():
            items = sorted(items, key=lambda x: x[0])
            t = np.asarray([x[0] for x in items])
            amp = np.stack([x[1] for x in items])
            rssis = [x[2] for x in items]
            nodes[node] = (build_node_image(t, amp, base),
                           build_node_scalars(len(items), rssis, base is not None))
        if not nodes:
            return None
        return Window(session_id="live", label="live", presence=-1, xy=None,
                      nodes=nodes)

    def infer(self, pipeline: Pipeline | None, room: dict | None) -> dict:
        self._maybe_load()
        if self.error:
            return {"state": "unavailable",
                    "unknown_reason": f"model load failed: {self.error}"}
        if self.ckpt is None:
            return {"state": "unavailable",
                    "unknown_reason": "no trained position model "
                                      "(run scripts/ruview-lite.sh train)"}
        info = self._model_info()
        if not beats_baselines(self.ckpt.get("eval")):
            return {"state": "unavailable", "model": info,
                    "unknown_reason": "model does not beat dumb baselines on "
                                      "held-out sessions — collect more data"}
        room_hash = geometry_hash(room) if room else None
        if room_hash != self.ckpt.get("geometry_hash"):
            return {"state": "unavailable", "model": info,
                    "unknown_reason": "room geometry changed since training — "
                                      "re-record and retrain"}
        if pipeline is None:
            return {"state": "unknown", "model": info,
                    "unknown_reason": "no live pipeline"}
        win = self._live_window(pipeline)
        if win is None:
            return {"state": "unknown", "model": info,
                    "unknown_reason": "not enough live CSI frames for a window"}
        pred = predict_window(self.ckpt["members"], win, self.ckpt["node_index"],
                              self.ckpt["xy_norm"], self.ckpt["train_embeddings"],
                              self.ckpt["ood_p95"])
        if pred is None:
            return {"state": "unknown", "model": info,
                    "unknown_reason": "no live node is known to the model — retrain"}
        p = pred["presence_prob"]
        common = {"presence_score": round(p, 3), "model": info,
                  "n_nodes_used": pred["n_nodes_used"]}
        if pred["ood_dist"] is not None and pred["ood_dist"] > pred["ood_p95"]:
            return {"state": "unknown", **common,
                    "unknown_reason": "input unlike anything in training data "
                                      "(out-of-distribution)"}
        if p <= self.P_EMPTY:
            return {"state": "empty", **common}
        if p < self.P_OCCUPIED:
            return {"state": "unknown", **common,
                    "unknown_reason": "presence confidence too low"}
        if pred["sigma_m"] > self.SIGMA_MAX_M:
            return {"state": "unknown", **common,
                    "unknown_reason": "position uncertainty too high "
                                      f"({pred['sigma_m']:.2f} m)"}
        x, y = pred["xy_m"]
        return {"state": "single_person", **common,
                "person": {"x": round(float(x), 2), "y": round(float(y), 2),
                           "sigma_m": round(pred["sigma_m"], 2),
                           "confidence": round(p, 3)}}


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
                   monitor: FrameMonitor, position_model: NeuralPositionRunner) -> web.Application:
    app = web.Application()
    app["pipeline"] = pipeline
    app["recorder"] = recorder
    app["monitor"] = monitor
    app["position_model"] = position_model
    app["training_job"] = TrainingJob()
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

    def current_room() -> dict:
        if room_path.exists():
            return json.loads(room_path.read_text())
        return DEFAULT_ROOM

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

    async def get_captures(_req):
        return web.json_response({"captures": capture_manifest(CAPTURE_DIR, current_room())})

    async def delete_capture(req):
        active = None
        if recorder.session is not None:
            active = recorder.session.get("path")
        try:
            return web.json_response(
                delete_capture_file(CAPTURE_DIR, req.match_info["name"], active))
        except FileNotFoundError:
            raise web.HTTPNotFound(text="capture not found")
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc))

    async def get_train(_req):
        return web.json_response(app["training_job"].status())

    async def post_train(_req):
        rows = capture_manifest(CAPTURE_DIR, current_room())
        captures = [CAPTURE_DIR / r["name"] for r in rows if r["usable_for_training"]]
        if not captures:
            raise web.HTTPBadRequest(text="no usable captures to train")
        try:
            status = await app["training_job"].start(captures)
        except ValueError as exc:
            raise web.HTTPConflict(text=str(exc))
        return web.json_response(status)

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
    app.router.add_get("/api/captures", get_captures)
    app.router.add_delete("/api/captures/{name}", delete_capture)
    app.router.add_get("/api/train", get_train)
    app.router.add_post("/api/train", post_train)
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
    position_model: NeuralPositionRunner = app["position_model"]
    doc = pipeline.snapshot()
    doc["recording"] = recorder.status()
    doc["training"] = app["training_job"].status()
    doc["frame_monitor"] = monitor.snapshot()
    room_p = STATE_DIR / "room.json"
    room = json.loads(room_p.read_text()) if room_p.exists() else None
    doc["position"] = position_model.infer(pipeline, room)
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
    position_model = NeuralPositionRunner(MODEL_PATH)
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
