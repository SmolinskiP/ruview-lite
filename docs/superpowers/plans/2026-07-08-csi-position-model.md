# CSI Position Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train and serve a PyTorch ensemble that maps 4 s multi-node CSI windows to `empty` / `single_person(x, y, σ)` / `unknown`, gated so it is never served unless it beats dumb baselines on held-out sessions.

**Architecture:** Shared per-node CNN encoder over [2×64×64] time-frequency windows + learned node-id embeddings + attention pooling over a dynamic node set + presence/position heads. 5-member ensemble. Offline training from labeled capture JSONL; leave-one-session-out evaluation vs majority/centroid/kNN baselines; server hot-loads the checkpoint and refuses to serve one that does not beat baselines.

**Tech Stack:** Python 3.13 (Windows venv at `.venv/Scripts/python.exe`), numpy, aiohttp (existing), PyTorch CPU (new).

Spec: `docs/superpowers/specs/2026-07-08-csi-position-model-design.md`.

## Global Constraints

- **Quality beats training time** (Patryk's explicit call) — full LOSO, 5-member ensemble, up to 200 epochs with early stopping. Never trade accuracy for wall-clock.
- README rule 1: no fabricated data on production paths; synthetic fixtures live only in tests and verify plumbing, never quality.
- README rule 3 in code: server refuses any checkpoint whose stored eval does not beat baselines.
- Node set is dynamic (2..20+); nothing hardcodes a node count.
- Tests are plain Python scripts (existing convention — no pytest): run with `.venv/Scripts/python.exe tests/test_X.py`, assert + print `OK`.
- Docs in English. Every experiment result goes into `docs/JOURNAL.md` with its protocol.
- Interpreter: `.venv/Scripts/python.exe` (Windows). All commands below run from repo root `F:\ruview-lite`.
- Window geometry: WIN_S=4.0, TIME_STEPS=64, N_SC=64, MIN_FRAMES=8, stride 1 s. Geometry hash rounds coordinates to 0.1 m.
- Unknown thresholds: P(occupied) ∈ (0.3, 0.7) → unknown; σ > 1.5 m → unknown; embedding distance > train P95 → unknown.

---

### Task 1: PyTorch dependency

**Files:** none (venv only)

**Interfaces:**
- Produces: importable `torch` in `.venv`.

- [ ] **Step 1: Install CPU torch**

Run: `.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu`
Expected: successful install (~200 MB wheel).

- [ ] **Step 2: Verify**

Run: `.venv/Scripts/python.exe -c "import torch; print(torch.__version__, torch.tensor([1.0]).sum().item())"`
Expected: prints a 2.x version and `1.0`.

No commit (nothing in-tree changed).

---

### Task 2: Per-frame RSSI in the live pipeline + stale docstring fix

The live pipeline stores one `last_rssi` per stream; training data has per-frame RSSI. The model's scalar features need per-frame RSSI live, or live `rssi_std` is always ~0 (train/serve skew found in review).

**Files:**
- Modify: `src/pipeline.py` (StreamState)
- Modify: `src/csi.py:56` (docstring only)
- Modify: `src/server.py` (two call sites reading `st.frames`)
- Test: `tests/test_pipeline_rssi.py`

**Interfaces:**
- Produces: `StreamState.frames` deque now holds `(t_mono, amp, rssi)` triples. `StreamState.window()` unchanged signature, still returns `np.ndarray` of amps. New method `StreamState.window_items(now, win_s) -> list[tuple[float, np.ndarray, int | None]]` used by live inference.

- [ ] **Step 1: Write the failing test**

Create `tests/test_pipeline_rssi.py`:

```python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import Pipeline, StreamState  # noqa: E402


def test_frames_carry_rssi():
    p = Pipeline(Path(__file__).parent / "_state_tmp", source="live")
    for i in range(6):
        p.feed(1, np.ones(64, dtype=np.float32) * (i + 1), rssi=-40 - i)
    st = p.streams[(1, 64)]
    assert all(len(item) == 3 for item in st.frames), "frames must be (t, amp, rssi)"
    rssis = [r for (_, _, r) in st.frames]
    assert rssis == [-40, -41, -42, -43, -44, -45]
    win = st.window(now=st.frames[-1][0])
    assert win is not None and win.shape == (6, 64), "window() must still return amps"
    items = st.window_items(now=st.frames[-1][0], win_s=10.0)
    assert len(items) == 6 and items[0][2] == -40


if __name__ == "__main__":
    test_frames_carry_rssi()
    print("test_frames_carry_rssi: OK")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe tests/test_pipeline_rssi.py`
Expected: FAIL (`ValueError`/`AssertionError` — frames are 2-tuples, no `window_items`).

- [ ] **Step 3: Implement**

In `src/pipeline.py`, change `StreamState`:

```python
    def push(self, t_mono: float, amp: np.ndarray, rssi: int | None = None) -> None:
        self.frames.append((t_mono, amp, rssi))
        self.total += 1
        cutoff = t_mono - RING_S
        while self.frames and self.frames[0][0] < cutoff:
            self.frames.popleft()

    def window(self, now: float, win_s: float = WINDOW_S) -> np.ndarray | None:
        rows = [a for (t, a, _) in self.frames if t >= now - win_s]
        if len(rows) < MIN_WIN_FRAMES:
            return None
        return np.stack(rows)

    def window_items(self, now: float, win_s: float = WINDOW_S
                     ) -> list[tuple[float, np.ndarray, int | None]]:
        return [(t, a, r) for (t, a, r) in self.frames if t >= now - win_s]

    def rate_hz(self, now: float) -> float:
        rows = sum(1 for (t, _, _) in self.frames if t >= now - RING_S)
        return rows / RING_S
```

In `Pipeline.feed`, change `st.push(now, amp)` to `st.push(now, amp, rssi)`.

In `src/server.py` `PositionModelRunner.infer`, replace

```python
            items = [(t, amp, st.last_rssi) for (t, amp) in st.frames if t >= now - win_s]
```

with

```python
            items = st.window_items(now, win_s)
```

In `src/csi.py` line 56, fix the docstring: `magic 0xC5110004` → `magic 0xC5110008`.

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/python.exe tests/test_pipeline_rssi.py && .venv/Scripts/python.exe tests/test_csi.py && .venv/Scripts/python.exe tests/test_fingerprint.py`
Expected: all `OK`.

- [ ] **Step 5: Commit**

```bash
git add src/pipeline.py src/csi.py src/server.py tests/test_pipeline_rssi.py
git commit -m "fix: per-frame RSSI in live pipeline (train/serve skew) + v2 magic docstring"
```

---

### Task 3: `src/windows.py` — labels, geometry hash, baseline loading

**Files:**
- Create: `src/windows.py`
- Test: `tests/test_windows.py`

**Interfaces:**
- Produces:
  - `presence_label(label: str) -> int | None` — 0 empty, 1 presence, None = not trainable (e.g. `debug`).
  - `geometry_hash(room: dict) -> str` — 12-hex digest of AP+node coords rounded to 0.1 m; walls and planned ghost nodes excluded.
  - `load_baseline_arrays(path: str | Path) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]` — `(node_id, n_sc) -> (mean, std)` from `state/baseline.json`.
  - Constants: `WIN_S=4.0`, `STRIDE_S=1.0`, `TIME_STEPS=64`, `N_SC=64`, `MIN_FRAMES=8`, `Z_CLIP=6.0`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_windows.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe tests/test_windows.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'windows'`.

- [ ] **Step 3: Implement**

Create `src/windows.py`:

```python
"""Shared CSI window building for offline training and live inference.

One window = WIN_S seconds of multi-node CSI turned into per-node tensors:
image [2, TIME_STEPS, N_SC] (gain-normalized amplitude + baseline z-score)
and scalars [coverage, rssi_mean, rssi_std, baseline_flag]. Both the
training-set builder (analysis/04) and the live server use THIS code —
one code path, no train/serve skew.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from csi import decode_iq

WIN_S = 4.0
STRIDE_S = 1.0
TIME_STEPS = 64
N_SC = 64
MIN_FRAMES = 8
Z_CLIP = 6.0
EXPECTED_HZ = 20.0

EMPTY_LABELS = {"empty", "baseline", "quiet", "no_person", "none"}
PRESENCE_LABELS = {"anchor", "walking", "standing", "sitting"}


def presence_label(label: str) -> int | None:
    """0 = empty, 1 = person present, None = not usable for training."""
    lab = (label or "").strip().lower()
    if lab in EMPTY_LABELS:
        return 0
    if lab in PRESENCE_LABELS:
        return 1
    return None


def geometry_hash(room: dict) -> str:
    """Fingerprint of the RF-relevant geometry: AP + real node positions.

    Coordinates round to 0.1 m (below sensing resolution — map-drag jitter
    must not fork the dataset). Walls are presentation-only and excluded;
    planned ghost nodes carry no data and are excluded.
    """
    pts: list = []
    ap = room.get("ap")
    if isinstance(ap, dict) and "x" in ap:
        pts.append(["ap", round(float(ap["x"]), 1), round(float(ap["y"]), 1)])
    for n in room.get("nodes", []) or []:
        if not isinstance(n, dict) or n.get("planned") or "x" not in n:
            continue
        pts.append([f"n{n.get('id')}", round(float(n["x"]), 1), round(float(n["y"]), 1)])
    pts.sort()
    return hashlib.sha1(json.dumps(pts).encode()).hexdigest()[:12]


def load_baseline_arrays(path: str | Path
                         ) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """(node_id, n_sc) -> (mean, std) from a state/baseline.json document."""
    p = Path(path)
    if not p.exists():
        return {}
    doc = json.loads(p.read_text())
    out: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for skey, d in doc.get("streams", {}).items():
        node, n_sc = (int(x) for x in skey.split(":"))
        out[(node, n_sc)] = (np.asarray(d["mean"], dtype=np.float32),
                             np.asarray(d["std"], dtype=np.float32))
    return out
```

- [ ] **Step 4: Run test**

Run: `.venv/Scripts/python.exe tests/test_windows.py`
Expected: 3× `OK`.

- [ ] **Step 5: Commit**

```bash
git add src/windows.py tests/test_windows.py
git commit -m "feat: window module — trainable-label policy, geometry hash, baseline loading"
```

---

### Task 4: `src/windows.py` — per-node image and scalar builders

**Files:**
- Modify: `src/windows.py` (append)
- Test: `tests/test_windows.py` (append)

**Interfaces:**
- Produces:
  - `build_node_image(t: np.ndarray, amp: np.ndarray, base: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray` — `[2, TIME_STEPS, N_SC]` float32. Accepts 64- or 128-SC input (128 pair-averaged to 64, baseline too).
  - `build_node_scalars(n_frames: int, rssis: list, has_baseline: bool, win_s: float = WIN_S) -> np.ndarray` — `[4]` float32: coverage, normalized RSSI mean, scaled RSSI std, baseline flag.

- [ ] **Step 1: Write the failing test** — append to `tests/test_windows.py` (and add calls under `__main__`):

```python
from windows import TIME_STEPS, Z_CLIP, build_node_image, build_node_scalars  # noqa: E402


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
    # HT40: 128 SC pair-averaged down to 64
    amp128 = rng.uniform(10, 40, (30, 128)).astype(np.float32)
    base128 = (np.full(128, 1.0, np.float32), np.full(128, 0.05, np.float32))
    img3 = build_node_image(t, amp128, base128)
    assert img3.shape == (2, TIME_STEPS, 64)


def test_build_node_scalars():
    s = build_node_scalars(40, [-60, -62, -58], True)
    assert s.shape == (4,) and s.dtype == np.float32
    assert s[0] == 0.5          # 40 frames / (20 Hz * 4 s)
    assert s[3] == 1.0
    s2 = build_node_scalars(200, [], False)
    assert s2[0] == 1.0 and s2[1] == 0.0 and s2[2] == 0.0 and s2[3] == 0.0
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/Scripts/python.exe tests/test_windows.py`
Expected: FAIL `ImportError: cannot import name 'build_node_image'`.

- [ ] **Step 3: Implement** — append to `src/windows.py`:

```python
def _pair_average(x: np.ndarray) -> np.ndarray:
    """Average adjacent pairs along the last axis (HT40 128 SC -> 64)."""
    return x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2).mean(axis=-1)


def build_node_image(t: np.ndarray, amp: np.ndarray,
                     base: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """One node's window -> [2, TIME_STEPS, N_SC] float32.

    ch0: gain-normalized amplitude resampled to a uniform TIME_STEPS grid
         (per-subcarrier linear interpolation — robust to uneven arrival).
    ch1: z-score of ch0 against the empty-room baseline, clipped to ±Z_CLIP;
         zeros when no baseline is available.
    """
    amp = np.asarray(amp, dtype=np.float32)
    if amp.shape[1] == 2 * N_SC:
        amp = _pair_average(amp)
        if base is not None:
            base = (_pair_average(base[0]), _pair_average(base[1]))
    norm = amp / (amp.mean(axis=1, keepdims=True) + 1e-6)
    if len(t) > 1:
        grid = np.linspace(t[0], t[-1], TIME_STEPS)
        res = np.empty((TIME_STEPS, norm.shape[1]), dtype=np.float32)
        for s in range(norm.shape[1]):
            res[:, s] = np.interp(grid, t, norm[:, s])
    else:
        res = np.repeat(norm[:1], TIME_STEPS, axis=0).astype(np.float32)
    if base is not None:
        mean, std = base
        std = np.where(std > 1e-6, std, np.nan)
        z = np.nan_to_num((res - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
        z = np.clip(z, -Z_CLIP, Z_CLIP).astype(np.float32)
    else:
        z = np.zeros_like(res)
    return np.stack([res, z])


def build_node_scalars(n_frames: int, rssis: list, has_baseline: bool,
                       win_s: float = WIN_S) -> np.ndarray:
    """[coverage, rssi_mean_norm, rssi_std_scaled, baseline_flag] float32."""
    coverage = min(1.0, n_frames / (EXPECTED_HZ * win_s))
    r = [float(x) for x in rssis if x is not None]
    rssi_mean = (float(np.mean(r)) + 60.0) / 30.0 if r else 0.0
    rssi_std = float(np.std(r)) / 10.0 if r else 0.0
    return np.asarray([coverage, rssi_mean, rssi_std,
                       1.0 if has_baseline else 0.0], dtype=np.float32)
```

- [ ] **Step 4: Run test**

Run: `.venv/Scripts/python.exe tests/test_windows.py`
Expected: all `OK`.

- [ ] **Step 5: Commit**

```bash
git add src/windows.py tests/test_windows.py
git commit -m "feat: per-node window image (amp + baseline z-score) and scalar features"
```

---

### Task 5: `src/windows.py` — capture loading into training windows

**Files:**
- Modify: `src/windows.py` (append)
- Create: `tests/fixtures.py` (synthetic capture generator, plumbing only)
- Test: `tests/test_windows.py` (append)

**Interfaces:**
- Produces:
  - `@dataclass Window: session_id: str; label: str; presence: int; xy: tuple[float, float] | None; nodes: dict[int, tuple[np.ndarray, np.ndarray]]` — nodes maps `node_id -> (image [2,64,64], scalars [4])`.
  - `load_capture_windows(paths, baselines, current_geo_hash=None, win_s=WIN_S, stride_s=STRIDE_S) -> tuple[list[Window], dict]` — the dict is a report: `{"sessions_used": [...], "sessions_skipped": {sid: reason}, "geo_hashes": {sid: hash}}`. Sessions whose label is untrainable or whose `room` snapshot hash mismatches `current_geo_hash` (when given) are skipped with a reason.
  - `tests/fixtures.py: make_capture(path, label, anchor, node_ids, n_frames=120, rate_hz=15.0, seed=0, room=None, amp_shift=0.0)` — writes a synthetic capture JSONL (capture_start + raw_csi lines matching server.py's writer format). `amp_shift` shifts the per-node amplitude pattern so different anchors are distinguishable.

- [ ] **Step 1: Create the fixture generator**

Create `tests/fixtures.py`:

```python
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
```

- [ ] **Step 2: Write the failing test** — append to `tests/test_windows.py`:

```python
from fixtures import DEFAULT_ROOM, make_capture  # noqa: E402
from windows import Window, load_capture_windows  # noqa: E402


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
```

- [ ] **Step 3: Run to verify it fails**

Run: `.venv/Scripts/python.exe tests/test_windows.py`
Expected: FAIL `ImportError: cannot import name 'Window'`.

- [ ] **Step 4: Implement** — append to `src/windows.py`:

```python
@dataclass
class Window:
    """One 4 s training/inference sample."""
    session_id: str
    label: str
    presence: int
    xy: tuple[float, float] | None
    nodes: dict[int, tuple[np.ndarray, np.ndarray]]  # id -> (image, scalars)


def _window_nodes(frames: dict[tuple[int, int], list],
                  baselines: dict) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per-node tensors from {(node, n_sc): [(t, amp, rssi), ...]}.

    If a node emits several subcarrier counts in one window, the stream with
    the most frames wins (in practice nodes emit one).
    """
    per_node: dict[int, tuple[int, list, tuple | None]] = {}
    for (node, n_sc), items in frames.items():
        if len(items) < MIN_FRAMES:
            continue
        prev = per_node.get(node)
        if prev is None or len(items) > prev[0]:
            per_node[node] = (len(items), items, baselines.get((node, n_sc)))
    out = {}
    for node, (_, items, base) in per_node.items():
        items = sorted(items, key=lambda x: x[0])
        t = np.asarray([x[0] for x in items], dtype=np.float64)
        amp = np.stack([x[1] for x in items])
        rssis = [x[2] for x in items]
        out[node] = (build_node_image(t, amp, base),
                     build_node_scalars(len(items), rssis, base is not None))
    return out


def load_capture_windows(paths, baselines: dict, current_geo_hash: str | None = None,
                         win_s: float = WIN_S, stride_s: float = STRIDE_S
                         ) -> tuple[list[Window], dict]:
    """Cut labeled capture sessions into overlapping training windows.

    Overlap between windows is fine because evaluation always splits by
    session, never by window. Sessions with untrainable labels (debug etc.)
    or a geometry snapshot that mismatches current_geo_hash are skipped.
    """
    windows: list[Window] = []
    report = {"sessions_used": [], "sessions_skipped": {}, "geo_hashes": {}}
    for path in paths:
        session_id, label, anchor, room = Path(path).stem, "unknown", None, None
        frames: dict[tuple[int, int], list] = {}
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("type") == "capture_start":
                    session_id = str(r.get("session_id") or session_id)
                    label = str(r.get("label") or label)
                    anchor = r.get("anchor")
                    room = r.get("room")
                elif r.get("type") == "raw_csi":
                    iq = decode_iq(bytes.fromhex(r["iq_hex"]))
                    amp = np.abs(iq).astype(np.float32)
                    key = (int(r["node_id"]), len(amp))
                    frames.setdefault(key, []).append(
                        (float(r["timestamp"]), amp, r.get("rssi")))
        pres = presence_label(label)
        if pres is None:
            report["sessions_skipped"][session_id] = f"untrainable label {label!r}"
            continue
        geo = geometry_hash(room) if room else None
        report["geo_hashes"][session_id] = geo
        if current_geo_hash is not None and geo != current_geo_hash:
            report["sessions_skipped"][session_id] = (
                f"geometry {geo} != current {current_geo_hash}")
            continue
        all_t = [t for items in frames.values() for (t, _, _) in items]
        if not all_t:
            report["sessions_skipped"][session_id] = "no frames"
            continue
        t0, t1 = min(all_t), max(all_t)
        xy = None
        if isinstance(anchor, dict) and "x" in anchor and "y" in anchor:
            xy = (float(anchor["x"]), float(anchor["y"]))
        n_before = len(windows)
        start = t0
        while start + win_s <= t1 + 1e-9:
            in_win = {k: [it for it in items if start <= it[0] < start + win_s]
                      for k, items in frames.items()}
            nodes = _window_nodes(in_win, baselines)
            if nodes:
                windows.append(Window(session_id=session_id, label=label,
                                      presence=pres, xy=xy, nodes=nodes))
            start += stride_s
        if len(windows) > n_before:
            report["sessions_used"].append(session_id)
        else:
            report["sessions_skipped"][session_id] = "no window had enough frames"
    return windows, report
```

- [ ] **Step 5: Run tests**

Run: `.venv/Scripts/python.exe tests/test_windows.py`
Expected: all `OK`.

- [ ] **Step 6: Commit**

```bash
git add src/windows.py tests/fixtures.py tests/test_windows.py
git commit -m "feat: capture sessions -> labeled training windows with geometry filtering"
```

---

### Task 6: `src/model.py` — network and batch collation

**Files:**
- Create: `src/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `windows.Window`, `windows.TIME_STEPS`, `windows.N_SC`.
- Produces:
  - `class CsiNet(nn.Module)` — `__init__(self, node_ids: list[int])`; `forward(images [B,N,2,64,64], scalars [B,N,4], node_idx [B,N] long, mask [B,N] bool) -> (presence_logits [B,2], pos_out [B,3], room_emb [B,96])`.
  - `collate(batch: list[Window], node_index: dict[int, int]) -> dict` with keys `images, scalars, node_idx, mask, presence [B] long, xy [B,2] float (NaN where unlabeled), xy_mask [B] bool`. Windows containing only unknown nodes yield mask rows of all-False — callers must filter (training does; inference reports).
  - Constants: `EMB_DIM=16, TOKEN_DIM=96, ENC_DIM=64`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_model.py`:

```python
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
    assert b["mask"].tolist() == [[True, True, True],
                                  [True, False, True],
                                  [False, True, False]]
    assert b["xy_mask"].tolist() == [True, False, False]
    pres, pos, emb = net(b["images"], b["scalars"], b["node_idx"], b["mask"])
    assert pres.shape == (3, 2) and pos.shape == (3, 3) and emb.shape == (3, 96)
    # unknown node ids are dropped by collate
    b2 = collate([_win("s4", 1, None, [1, 99], seed=4)], node_index)
    assert b2["mask"].tolist() == [[True, False]] or b2["mask"].shape[1] == 1


if __name__ == "__main__":
    torch.manual_seed(0)
    test_forward_shapes()
    print("test_forward_shapes: OK")
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/Scripts/python.exe tests/test_model.py`
Expected: FAIL `ModuleNotFoundError: No module named 'model'`.

- [ ] **Step 3: Implement**

Create `src/model.py`:

```python
"""CSI position network, training, evaluation, checkpoint I/O.

Design: docs/superpowers/specs/2026-07-08-csi-position-model-design.md.
Per-node shared CNN encoder + node-id embedding -> attention pooling over a
dynamic node set -> presence head (empty/occupied) and position head
(x, y, log sigma). Served only via checkpoints whose stored evaluation beats
the dumb baselines (README rule 3).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from windows import N_SC, TIME_STEPS, Window

EMB_DIM = 16
TOKEN_DIM = 96
ENC_DIM = 64


class NodeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, ENC_DIM, 3, padding=1), nn.BatchNorm2d(ENC_DIM), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B*,2,T,S] -> [B*,ENC_DIM]
        return self.conv(x).flatten(1)


class CsiNet(nn.Module):
    def __init__(self, node_ids: list[int]):
        super().__init__()
        self.node_ids = sorted(int(n) for n in node_ids)
        self.embed = nn.Embedding(len(self.node_ids), EMB_DIM)
        self.encoder = NodeEncoder()
        self.token = nn.Linear(ENC_DIM + 4 + EMB_DIM, TOKEN_DIM)
        self.query = nn.Parameter(torch.randn(TOKEN_DIM) * 0.1)
        self.presence = nn.Linear(TOKEN_DIM, 2)
        self.position = nn.Linear(TOKEN_DIM, 3)

    def forward(self, images, scalars, node_idx, mask):
        b, n = images.shape[:2]
        enc = self.encoder(images.reshape(b * n, 2, TIME_STEPS, N_SC)).reshape(b, n, -1)
        tok = torch.relu(self.token(torch.cat([enc, scalars, self.embed(node_idx)], -1)))
        att = (tok @ self.query) / TOKEN_DIM ** 0.5
        att = att.masked_fill(~mask, -1e9).softmax(-1)
        att = att * mask  # rows with no live node stay all-zero, not uniform
        room = (att.unsqueeze(-1) * tok).sum(1)
        return self.presence(room), self.position(room), room


def collate(batch: list[Window], node_index: dict[int, int]) -> dict:
    """Pad a list of Windows into batch tensors; unknown node ids dropped."""
    known = [[nid for nid in w.nodes if nid in node_index] for w in batch]
    n_max = max((len(k) for k in known), default=0) or 1
    b = len(batch)
    images = torch.zeros(b, n_max, 2, TIME_STEPS, N_SC)
    scalars = torch.zeros(b, n_max, 4)
    node_idx = torch.zeros(b, n_max, dtype=torch.long)
    mask = torch.zeros(b, n_max, dtype=torch.bool)
    presence = torch.zeros(b, dtype=torch.long)
    xy = torch.full((b, 2), float("nan"))
    xy_mask = torch.zeros(b, dtype=torch.bool)
    for i, w in enumerate(batch):
        # deterministic slot order so mask patterns are stable across calls
        for j, nid in enumerate(sorted(known[i], key=lambda x: node_index[x])):
            img, sca = w.nodes[nid]
            images[i, j] = torch.from_numpy(img)
            scalars[i, j] = torch.from_numpy(sca)
            node_idx[i, j] = node_index[nid]
            mask[i, j] = True
        presence[i] = int(w.presence)
        if w.xy is not None:
            xy[i, 0], xy[i, 1] = float(w.xy[0]), float(w.xy[1])
            xy_mask[i] = True
    return {"images": images, "scalars": scalars, "node_idx": node_idx,
            "mask": mask, "presence": presence, "xy": xy, "xy_mask": xy_mask}
```

Note for the implementer: with the sorted-slot policy above, a window whose
nodes are `{2}` against registry `[1,2,3]` puts node 2 in slot 0 — the test's
mask expectation `[False, True, False]` will then fail. Adjust the collate to
place node `nid` at slot `j` chosen by enumeration order of the batch's union
OR fix the test to sort per-window. **Pick the simple contract: slots are
per-window, ordered by node_index; masks are `[True]*len(known)+[False]*rest`.**
Update the test's expected masks accordingly:

```python
    assert b["mask"].tolist() == [[True, True, True],
                                  [True, True, False],
                                  [True, False, False]]
```

- [ ] **Step 4: Run test**

Run: `.venv/Scripts/python.exe tests/test_model.py`
Expected: `test_forward_shapes: OK`.

- [ ] **Step 5: Commit**

```bash
git add src/model.py tests/test_model.py
git commit -m "feat: CsiNet — shared node encoder, attention pooling, presence/position heads"
```

---

### Task 7: `src/model.py` — loss, augmentation, ensemble training

**Files:**
- Modify: `src/model.py` (append)
- Test: `tests/test_model.py` (append)

**Interfaces:**
- Produces:
  - `loss_fn(pres_logits, pos_out, presence, xy_norm, xy_mask) -> torch.Tensor` — CE + Gaussian NLL masked to labeled-xy rows. `xy_norm` already normalized.
  - `class XyNorm` — `fit(points: list[tuple[float,float]], room: dict) -> XyNorm`; fields `x0, y0, scale`; `to_norm(xy)`, `to_m(xy_norm)`, `sigma_to_m(log_sigma)`; `to_dict()/from_dict()`.
  - `augment_batch(batch: dict, p_node_drop=0.15, sc_drop=0.10, amp_jitter=0.10, noise=0.02, generator=None) -> dict` (in-place ok).
  - `train_ensemble(windows, node_ids, xy_norm, n_members=5, epochs=200, batch_size=64, lr=1e-3, val_frac=0.15, patience=20, seed0=0, quiet=False) -> list[CsiNet]`.

- [ ] **Step 1: Write the failing test** — append to `tests/test_model.py`:

```python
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


def test_train_ensemble_smoke():
    torch.manual_seed(0)
    wins = ([_win(f"e{i}", 0, None, [1, 2], seed=i) for i in range(8)] +
            [_win(f"a{i}", 1, (2.0, 1.0), [1, 2], seed=100 + i) for i in range(8)])
    xy_norm = XyNorm.fit([(2.0, 1.0)], room={"ap": {"x": 0, "y": 0}, "nodes": []})
    members = train_ensemble(wins, node_ids=[1, 2], xy_norm=xy_norm,
                             n_members=2, epochs=3, batch_size=4, quiet=True)
    assert len(members) == 2
    assert all(isinstance(m, CsiNet) for m in members)
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/Scripts/python.exe tests/test_model.py`
Expected: FAIL `ImportError`.

- [ ] **Step 3: Implement** — append to `src/model.py`:

```python
class XyNorm:
    """Isotropic map coords <-> normalized model space. One scale for both
    axes so the predicted sigma converts to meters by a single multiply."""

    def __init__(self, x0: float, y0: float, scale: float):
        self.x0, self.y0, self.scale = float(x0), float(y0), float(scale)

    @classmethod
    def fit(cls, points: list, room: dict) -> "XyNorm":
        pts = [(float(x), float(y)) for (x, y) in points]
        ap = room.get("ap")
        if isinstance(ap, dict) and "x" in ap:
            pts.append((float(ap["x"]), float(ap["y"])))
        for n in room.get("nodes", []) or []:
            if isinstance(n, dict) and "x" in n and not n.get("planned"):
                pts.append((float(n["x"]), float(n["y"])))
        if not pts:
            return cls(0.0, 0.0, 1.0)
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        scale = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
        return cls(min(xs), min(ys), scale)

    def to_norm(self, xy):  # meters -> [0..~1]
        return ((xy[0] - self.x0) / self.scale, (xy[1] - self.y0) / self.scale)

    def to_m(self, xy_n):
        return (xy_n[0] * self.scale + self.x0, xy_n[1] * self.scale + self.y0)

    def sigma_to_m(self, log_sigma: float) -> float:
        return float(np.exp(log_sigma) * self.scale)

    def to_dict(self) -> dict:
        return {"x0": self.x0, "y0": self.y0, "scale": self.scale}

    @classmethod
    def from_dict(cls, d: dict) -> "XyNorm":
        return cls(d["x0"], d["y0"], d["scale"])


def loss_fn(pres_logits, pos_out, presence, xy_norm_t, xy_mask):
    """Cross-entropy on presence + Gaussian NLL on (x, y, log sigma), the
    position term masked to rows that actually carry an anchor label."""
    loss = F.cross_entropy(pres_logits, presence)
    if xy_mask.any():
        mu = pos_out[xy_mask, :2]
        log_s = pos_out[xy_mask, 2].clamp(-4.0, 3.0)
        d2 = ((mu - xy_norm_t[xy_mask]) ** 2).sum(-1)
        loss = loss + (d2 / (2 * torch.exp(2 * log_s)) + 2 * log_s).mean()
    return loss


def augment_batch(batch: dict, p_node_drop=0.15, sc_drop=0.10, amp_jitter=0.10,
                  noise=0.02, generator=None) -> dict:
    """Training-time augmentation. Node dropout only when >=2 nodes remain."""
    g = generator
    images, mask = batch["images"], batch["mask"]
    b, n = mask.shape
    # whole-node dropout
    drop = (torch.rand(b, n, generator=g) < p_node_drop) & mask
    keep_count = (mask & ~drop).sum(-1)
    drop[keep_count == 0] = False  # never drop the last node
    batch["mask"] = mask & ~drop
    # subcarrier dropout (channel columns) on ch0+ch1
    sc_mask = (torch.rand(b, n, 1, 1, images.shape[-1], generator=g) < sc_drop)
    images = images.masked_fill(sc_mask, 0.0)
    # amplitude jitter + gaussian noise on ch0 only
    jit = 1.0 + (torch.rand(b, n, 1, 1, generator=g) * 2 - 1) * amp_jitter
    images[:, :, 0] = images[:, :, 0] * jit + torch.randn(
        images[:, :, 0].shape, generator=g) * noise
    batch["images"] = images
    return batch


def _epoch(net, opt, batches, xy_norm, train: bool, augment: bool, g=None):
    net.train(train)
    total, count = 0.0, 0
    for batch in batches:
        bt = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        if augment:
            bt = augment_batch(bt, generator=g)
        rows = bt["mask"].any(-1)
        if not rows.any():
            continue
        xy_n = bt["xy"].clone()
        ok = bt["xy_mask"]
        if ok.any():
            pts = torch.stack([torch.tensor(xy_norm.to_norm((float(x), float(y))))
                               for x, y in bt["xy"][ok].tolist()])
            xy_n[ok] = pts.float()
        pres, pos, _ = net(bt["images"][rows], bt["scalars"][rows],
                           bt["node_idx"][rows], bt["mask"][rows])
        loss = loss_fn(pres, pos, bt["presence"][rows], xy_n[rows], ok[rows])
        if train:
            opt.zero_grad()
            loss.backward()
            opt.step()
        total += float(loss) * int(rows.sum())
        count += int(rows.sum())
    return total / max(count, 1)


def train_ensemble(windows: list[Window], node_ids: list[int], xy_norm: XyNorm,
                   n_members=5, epochs=200, batch_size=64, lr=1e-3,
                   val_frac=0.15, patience=20, seed0=0, quiet=False) -> list[CsiNet]:
    node_index = {n: i for i, n in enumerate(sorted(node_ids))}
    members = []
    for m in range(n_members):
        seed = seed0 + m
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(windows))
        n_val = max(1, int(len(windows) * val_frac))
        val_ids = set(order[:n_val].tolist())
        train_w = [w for i, w in enumerate(windows) if i not in val_ids]
        val_w = [w for i, w in enumerate(windows) if i in val_ids]
        tb = [collate(train_w[i:i + batch_size], node_index)
              for i in range(0, len(train_w), batch_size)]
        vb = [collate(val_w[i:i + batch_size], node_index)
              for i in range(0, len(val_w), batch_size)]
        net = CsiNet(sorted(node_ids))
        opt = torch.optim.AdamW(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best, best_state, bad = float("inf"), None, 0
        for ep in range(epochs):
            _epoch(net, opt, tb, xy_norm, train=True, augment=True)
            with torch.no_grad():
                vl = _epoch(net, None, vb, xy_norm, train=False, augment=False)
            sched.step()
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
            if not quiet and ep % 10 == 0:
                print(f"  member {m} epoch {ep}: val_loss={vl:.4f}")
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        members.append(net)
    return members
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/python.exe tests/test_model.py`
Expected: all `OK` (smoke training takes tens of seconds on CPU).

- [ ] **Step 5: Commit**

```bash
git add src/model.py tests/test_model.py
git commit -m "feat: masked multi-task loss, CSI augmentations, ensemble training loop"
```

---

### Task 8: `src/model.py` — checkpoint I/O, prediction, OOD

**Files:**
- Modify: `src/model.py` (append)
- Test: `tests/test_model.py` (append)

**Interfaces:**
- Produces:
  - `save_checkpoint(path, members, node_ids, xy_norm, geometry_hash, eval_report, train_embeddings, ood_p95, meta=None)` — single `torch.save` file.
  - `load_checkpoint(path) -> dict` with keys `members (list[CsiNet], eval mode), node_ids, node_index, xy_norm (XyNorm), geometry_hash, eval, train_embeddings (tensor [R,96]), ood_p95 (float), meta`.
  - `compute_embeddings(members, windows, node_index) -> torch.Tensor [len(windows), 96]` — member-mean room embeddings.
  - `ood_threshold(emb: torch.Tensor) -> float` — P95 of leave-self-out nearest-neighbor distances.
  - `predict_window(members, window: Window, node_index, xy_norm, train_embeddings=None, ood_p95=None) -> dict | None` — None if no known node has data; else `{presence_prob, xy_m (x, y), sigma_m, ood_dist, ood_p95, n_nodes_used}`.

- [ ] **Step 1: Write the failing test** — append to `tests/test_model.py`:

```python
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/Scripts/python.exe tests/test_model.py`
Expected: FAIL `ImportError`.

- [ ] **Step 3: Implement** — append to `src/model.py`:

```python
def compute_embeddings(members, windows, node_index) -> torch.Tensor:
    """Member-mean room embedding per window (OOD reference set)."""
    out = []
    with torch.no_grad():
        for i in range(0, len(windows), 64):
            b = collate(windows[i:i + 64], node_index)
            embs = [m(b["images"], b["scalars"], b["node_idx"], b["mask"])[2]
                    for m in members]
            out.append(torch.stack(embs).mean(0))
    return torch.cat(out) if out else torch.zeros(0, TOKEN_DIM)


def ood_threshold(emb: torch.Tensor) -> float:
    """P95 of leave-self-out nearest-neighbor distances among train embeddings."""
    if len(emb) < 3:
        return float("inf")
    d = torch.cdist(emb, emb)
    d.fill_diagonal_(float("inf"))
    return float(torch.quantile(d.min(dim=1).values, 0.95))


def predict_window(members, window: Window, node_index, xy_norm,
                   train_embeddings=None, ood_p95=None) -> dict | None:
    known = [n for n in window.nodes if n in node_index]
    if not known:
        return None
    b = collate([window], node_index)
    probs, mus, sigmas, embs = [], [], [], []
    with torch.no_grad():
        for m in members:
            pres, pos, emb = m(b["images"], b["scalars"], b["node_idx"], b["mask"])
            probs.append(float(pres.softmax(-1)[0, 1]))
            mus.append([float(pos[0, 0]), float(pos[0, 1])])
            sigmas.append(float(pos[0, 2].clamp(-4.0, 3.0)))
            embs.append(emb[0])
    mu = np.mean(mus, axis=0)
    spread_n = float(np.mean(np.linalg.norm(np.asarray(mus) - mu, axis=1)))
    sigma_net_m = float(np.mean([xy_norm.sigma_to_m(s) for s in sigmas]))
    sigma_m = float(np.hypot(sigma_net_m, spread_n * xy_norm.scale))
    ood_dist = None
    if train_embeddings is not None and len(train_embeddings):
        e = torch.stack(embs).mean(0)
        ood_dist = float(torch.cdist(e[None], train_embeddings).min())
    return {"presence_prob": float(np.mean(probs)),
            "xy_m": xy_norm.to_m((float(mu[0]), float(mu[1]))),
            "sigma_m": sigma_m,
            "ood_dist": ood_dist, "ood_p95": ood_p95,
            "n_nodes_used": len(known)}


def save_checkpoint(path, members, node_ids, xy_norm, geometry_hash, eval_report,
                    train_embeddings, ood_p95, meta=None) -> None:
    torch.save({
        "kind": "csi_position_ensemble_v1",
        "members": [m.state_dict() for m in members],
        "node_ids": sorted(int(n) for n in node_ids),
        "xy_norm": xy_norm.to_dict(),
        "geometry_hash": geometry_hash,
        "eval": eval_report,
        "train_embeddings": train_embeddings,
        "ood_p95": float(ood_p95),
        "meta": meta or {},
    }, path)


def load_checkpoint(path) -> dict:
    doc = torch.load(path, map_location="cpu", weights_only=False)
    node_ids = doc["node_ids"]
    members = []
    for sd in doc["members"]:
        net = CsiNet(node_ids)
        net.load_state_dict(sd)
        net.eval()
        members.append(net)
    return {"members": members, "node_ids": node_ids,
            "node_index": {n: i for i, n in enumerate(sorted(node_ids))},
            "xy_norm": XyNorm.from_dict(doc["xy_norm"]),
            "geometry_hash": doc["geometry_hash"], "eval": doc["eval"],
            "train_embeddings": doc["train_embeddings"],
            "ood_p95": doc["ood_p95"], "meta": doc.get("meta", {})}
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/python.exe tests/test_model.py`
Expected: all `OK`.

- [ ] **Step 5: Commit**

```bash
git add src/model.py tests/test_model.py
git commit -m "feat: ensemble checkpoint I/O, live prediction, embedding OOD detector"
```

---

### Task 9: `src/model.py` — the beats-baselines gate

**Files:**
- Modify: `src/model.py` (append)
- Test: `tests/test_model.py` (append)

**Interfaces:**
- Produces: `beats_baselines(eval_report: dict | None) -> bool`. Rule (spec): presence accuracy strictly above majority-class AND position median error strictly below BOTH centroid and kNN medians. Missing/malformed report → False.

- [ ] **Step 1: Write the failing test** — append to `tests/test_model.py`:

```python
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
    assert beats_baselines(None) is False
    assert beats_baselines({}) is False
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/Scripts/python.exe tests/test_model.py`
Expected: FAIL `ImportError`.

- [ ] **Step 3: Implement** — append to `src/model.py`:

```python
def beats_baselines(eval_report: dict | None) -> bool:
    """README rule 3 as code. The server must not serve a model that fails
    this; analysis/04 stores the LOSO report in the checkpoint for it."""
    try:
        p, q = eval_report["presence"], eval_report["position"]
        return (float(p["net_acc"]) > float(p["majority_acc"])
                and float(q["net_median_m"]) < float(q["centroid_median_m"])
                and float(q["net_median_m"]) < float(q["knn_median_m"]))
    except (KeyError, TypeError, ValueError):
        return False
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/python.exe tests/test_model.py`
Expected: all `OK`.

- [ ] **Step 5: Commit**

```bash
git add src/model.py tests/test_model.py
git commit -m "feat: beats_baselines gate (README rule 3 as code)"
```

---

### Task 10: `analysis/04_train_net.py` — LOSO evaluation + final training CLI

**Files:**
- Create: `analysis/04_train_net.py`
- Test: `tests/test_train_net.py`

**Interfaces:**
- Consumes: everything from Tasks 3–9; `fingerprint.build_feature_table`, `fingerprint.KnnFingerprint`, `fingerprint.label_is_presence` for the kNN baseline.
- Produces: CLI `python analysis/04_train_net.py CAPTURES... [--model-out state/position-net.pt] [--members 5] [--epochs 200] [--quick]`. `--quick` = 2 members / 3 epochs (tests only). Writes one checkpoint with the LOSO report inside; prints the report with the protocol.

- [ ] **Step 1: Write the CLI**

Create `analysis/04_train_net.py`:

```python
"""Experiment 04 — train/evaluate the CSI position ensemble.

Protocol (README rule 2 — the numbers below mean nothing without this):
- Input: labeled `data/captures/*.jsonl` from live ESP nodes. Sessions with
  untrainable labels (debug etc.) or a geometry snapshot that mismatches the
  current room are excluded and listed.
- Rows: 4 s windows, 1 s stride, grouped by session.
- Evaluation: leave-one-session-out. Presence = all windows; position = only
  anchor windows. Full ensembles are retrained per fold (quality > time).
- Baselines reported next to the net: majority-class + centroid-of-training-
  anchors + the kNN fingerprint (src/fingerprint.py) evaluated on the SAME
  session splits with its own features.
- The final ensemble trains on all usable sessions; the LOSO report is stored
  inside the checkpoint. The server refuses checkpoints that do not beat the
  baselines — this script writes the report either way and says so honestly.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fingerprint import KnnFingerprint, build_feature_table, label_is_presence  # noqa: E402
from model import (XyNorm, beats_baselines, compute_embeddings, ood_threshold,  # noqa: E402
                   predict_window, save_checkpoint, train_ensemble)
from windows import geometry_hash, load_baseline_arrays, load_capture_windows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def knn_fold_metrics(paths, test_session: str) -> dict:
    """kNN baseline on the same session split, using its own 5 s features."""
    table = build_feature_table(paths)
    keep = [i for i, lab in enumerate(table.labels)
            if lab.lower() in {"empty", "anchor", "walking", "standing", "sitting",
                               "baseline", "quiet", "no_person", "none"}]
    labs = [table.labels[i] for i in keep]
    sess = [table.sessions[i] for i in keep]
    anch = [table.anchors[i] for i in keep]
    x = table.x[keep]
    tr = [i for i, s in enumerate(sess) if s != test_session]
    te = [i for i, s in enumerate(sess) if s == test_session]
    out = {"pres_true": [], "pres_pred": [], "pos_err": []}
    if not tr or not te:
        return out
    from fingerprint import FeatureTable
    sub = FeatureTable(names=table.names, x=x[tr], labels=[labs[i] for i in tr],
                       sessions=[sess[i] for i in tr], anchors=[anch[i] for i in tr])
    knn = KnnFingerprint.fit(sub)
    for i in te:
        pred = knn.predict(x[i])
        out["pres_true"].append(label_is_presence(labs[i]))
        out["pres_pred"].append(bool(pred["presence"]))
        a = anch[i]
        if isinstance(a, dict) and "x" in a and pred.get("position"):
            p = pred["position"]
            out["pos_err"].append(float(np.hypot(p["x"] - a["x"], p["y"] - a["y"])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", nargs="+")
    ap.add_argument("--model-out", default=str(ROOT / "state" / "position-net.pt"))
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--quick", action="store_true",
                    help="2 members / 3 epochs — plumbing tests only")
    ap.add_argument("--room", default=str(ROOT / "state" / "room.json"))
    ap.add_argument("--baseline", default=str(ROOT / "state" / "baseline.json"))
    args = ap.parse_args()
    members_n = 2 if args.quick else args.members
    epochs = 3 if args.quick else args.epochs

    room = json.loads(Path(args.room).read_text()) if Path(args.room).exists() else {}
    geo = geometry_hash(room) if room else None
    baselines = load_baseline_arrays(args.baseline)
    windows, report = load_capture_windows(args.captures, baselines,
                                           current_geo_hash=geo)
    print(f"windows={len(windows)} sessions_used={report['sessions_used']}")
    for sid, why in report["sessions_skipped"].items():
        print(f"  skipped {sid}: {why}")
    if not windows:
        raise SystemExit("no usable windows; record labeled captures first")

    sessions = sorted({w.session_id for w in windows})
    node_ids = sorted({n for w in windows for n in w.nodes})
    anchor_pts = [w.xy for w in windows if w.xy is not None]
    xy_norm = XyNorm.fit(anchor_pts, room)

    # ---- leave-one-session-out ----
    pres_true, pres_net, pres_maj, err_net, err_cent = [], [], [], [], []
    knn_pt, knn_pp, knn_err = [], [], []
    for sid in sessions:
        train_w = [w for w in windows if w.session_id != sid]
        test_w = [w for w in windows if w.session_id == sid]
        if not train_w or not test_w:
            continue
        if len({w.presence for w in train_w}) < 2:
            print(f"fold {sid}: train side lacks both classes — skipped")
            continue
        print(f"fold {sid}: train={len(train_w)} test={len(test_w)}")
        node_index = {n: i for i, n in enumerate(node_ids)}
        members = train_ensemble(train_w, node_ids, xy_norm,
                                 n_members=members_n, epochs=epochs, quiet=True)
        majority = int(np.mean([w.presence for w in train_w]) >= 0.5)
        tr_anchors = [w.xy for w in train_w if w.xy is not None]
        centroid = (np.mean([a[0] for a in tr_anchors]),
                    np.mean([a[1] for a in tr_anchors])) if tr_anchors else None
        for w in test_w:
            pred = predict_window(members, w, node_index, xy_norm)
            if pred is None:
                continue
            pres_true.append(w.presence)
            pres_net.append(int(pred["presence_prob"] >= 0.5))
            pres_maj.append(majority)
            if w.xy is not None and centroid is not None:
                x, y = pred["xy_m"]
                err_net.append(float(np.hypot(x - w.xy[0], y - w.xy[1])))
                err_cent.append(float(np.hypot(centroid[0] - w.xy[0],
                                               centroid[1] - w.xy[1])))
        k = knn_fold_metrics(args.captures, sid)
        knn_pt += k["pres_true"]; knn_pp += k["pres_pred"]; knn_err += k["pos_err"]

    def acc(a, b):
        return float(np.mean(np.asarray(a) == np.asarray(b))) if a else float("nan")

    eval_report = {
        "protocol": "LOSO by session; presence=all windows; position=anchor windows",
        "windows": len(windows), "sessions": sessions, "node_ids": node_ids,
        "presence": {
            "n": len(pres_true),
            "net_acc": acc(pres_net, pres_true),
            "majority_acc": acc(pres_maj, pres_true),
            "knn_acc": acc(knn_pp, knn_pt),
        },
        "position": {
            "n": len(err_net),
            "net_median_m": float(np.median(err_net)) if err_net else float("nan"),
            "net_mean_m": float(np.mean(err_net)) if err_net else float("nan"),
            "centroid_median_m": float(np.median(err_cent)) if err_cent else float("nan"),
            "knn_median_m": float(np.median(knn_err)) if knn_err else float("nan"),
        },
    }
    eval_report["beats_baselines"] = beats_baselines(eval_report)
    print(json.dumps(eval_report, indent=2))
    if eval_report["beats_baselines"]:
        print("VERDICT: beats baselines — the server will serve this checkpoint.")
    else:
        print("VERDICT: does NOT beat baselines — the server will refuse it. "
              "Collect more labeled sessions and retrain.")

    # ---- final ensemble on all usable sessions ----
    members = train_ensemble(windows, node_ids, xy_norm,
                             n_members=members_n, epochs=epochs, quiet=False)
    node_index = {n: i for i, n in enumerate(node_ids)}
    emb = compute_embeddings(members, windows, node_index)
    save_checkpoint(args.model_out, members, node_ids, xy_norm, geo, eval_report,
                    emb, ood_threshold(emb),
                    meta={"created": time.time(), "captures": [str(p) for p in args.captures],
                          "members": members_n, "epochs": epochs, "quick": args.quick})
    print(f"wrote checkpoint: {args.model_out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write the end-to-end plumbing test**

Create `tests/test_train_net.py`:

```python
"""End-to-end plumbing test for analysis/04 in --quick mode on synthetic
captures. Verifies the pipeline runs and the checkpoint carries the eval
report — it makes NO claim about model quality (README rule 1)."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import DEFAULT_ROOM, make_capture  # noqa: E402
from model import load_checkpoint  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def test_quick_train(tmpdir=Path(__file__).parent):
    caps = []
    import json
    room_path = tmpdir / "_room_tmp.json"
    room_path.write_text(json.dumps(DEFAULT_ROOM))
    for i, (label, anchor, shift) in enumerate([
            ("empty", None, 0.0), ("empty", None, 0.0),
            ("anchor", {"x": 1.5, "y": 1.0}, 2.0),
            ("anchor", {"x": 4.5, "y": 1.0}, 5.0)]):
        p = tmpdir / f"_fx_train_{i}.jsonl"
        make_capture(p, label, anchor, [1, 2, 3], seed=10 + i,
                     room=DEFAULT_ROOM, amp_shift=shift)
        caps.append(str(p))
    out = tmpdir / "_ckpt_train.pt"
    r = subprocess.run(
        [PY, str(ROOT / "analysis" / "04_train_net.py"), *caps, "--quick",
         "--model-out", str(out), "--room", str(room_path),
         "--baseline", str(tmpdir / "_no_baseline.json")],
        capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "VERDICT" in r.stdout
    ck = load_checkpoint(out)
    assert "presence" in ck["eval"] and "position" in ck["eval"]
    assert ck["node_ids"] == [1, 2, 3]
    assert ck["meta"]["quick"] is True
    out.unlink(); room_path.unlink()
    for c in caps:
        Path(c).unlink()


if __name__ == "__main__":
    test_quick_train()
    print("test_quick_train: OK")
```

- [ ] **Step 3: Run the test**

Run: `.venv/Scripts/python.exe tests/test_train_net.py`
Expected: `test_quick_train: OK` (a few minutes on CPU — quick mode).

- [ ] **Step 4: Commit**

```bash
git add analysis/04_train_net.py tests/test_train_net.py
git commit -m "feat: experiment 04 — LOSO eval vs baselines + ensemble training CLI"
```

---

### Task 11: Capture provenance + geometry-move warning (server + UI)

**Files:**
- Modify: `src/server.py` (CaptureRecorder.start, put_room handler)
- Modify: `ui/index.html` (room save call, around line 726)
- Test: `tests/test_recorder.py`

**Interfaces:**
- Produces:
  - `capture_start` lines gain `"baseline_hash": <12-hex sha1 of state/baseline.json bytes> | None` and `"geometry_hash": <12-hex> | None`.
  - `PUT /api/room` response becomes `{"ok": true, "invalidated_sessions": N}` where N = trainable capture sessions whose stored geometry hash differs from the new room's.

- [ ] **Step 1: Write the failing test**

Create `tests/test_recorder.py`:

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from server import CaptureRecorder  # noqa: E402
from windows import geometry_hash  # noqa: E402


def test_capture_start_provenance(tmpdir=Path(__file__).parent / "_rec_tmp"):
    tmpdir.mkdir(exist_ok=True)
    room_path = tmpdir / "room.json"
    room = {"walls": [], "ap": {"x": 1, "y": 1}, "nodes": [{"id": 1, "x": 0, "y": 0}]}
    room_path.write_text(json.dumps(room))
    baseline_path = tmpdir / "baseline.json"
    baseline_path.write_text('{"meta": {}, "streams": {}}')
    rec = CaptureRecorder(tmpdir / "caps", room_path, baseline_path)
    rec.start("empty")
    rec.stop()
    files = list((tmpdir / "caps").glob("*.jsonl"))
    assert files, "capture file must exist"
    first = json.loads(files[0].read_text().splitlines()[0])
    assert first["type"] == "capture_start"
    assert first["geometry_hash"] == geometry_hash(room)
    assert isinstance(first["baseline_hash"], str) and len(first["baseline_hash"]) == 12
    for f in files:
        f.unlink()


if __name__ == "__main__":
    test_capture_start_provenance()
    print("test_capture_start_provenance: OK")
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/Scripts/python.exe tests/test_recorder.py`
Expected: FAIL (`CaptureRecorder.__init__` takes 2 positional args / KeyError).

- [ ] **Step 3: Implement**

In `src/server.py`:

a) Import at the top (with the other `src` imports): `from windows import geometry_hash  # noqa: E402` and `import hashlib`.

b) `CaptureRecorder.__init__` gains a third argument:

```python
    def __init__(self, capture_dir: Path, room_path: Path, baseline_path: Path | None = None):
        self.capture_dir = Path(capture_dir)
        self.room_path = Path(room_path)
        self.baseline_path = Path(baseline_path) if baseline_path else None
```

c) In `CaptureRecorder.start`, after `room = ...`, add:

```python
        geo = geometry_hash(room) if room else None
        baseline_hash = None
        if self.baseline_path is not None and self.baseline_path.exists():
            baseline_hash = hashlib.sha1(self.baseline_path.read_bytes()).hexdigest()[:12]
```

and extend the `self._write({...})` capture_start doc with:

```python
            "geometry_hash": geo,
            "baseline_hash": baseline_hash,
```

d) In `main()`, construct the recorder as:

```python
    recorder = CaptureRecorder(CAPTURE_DIR, room_path, STATE_DIR / "baseline.json")
```

e) Replace the `put_room` handler:

```python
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
```

f) In `ui/index.html`, locate the room save (`await fetch("/api/room", {` around line 726) and consume the response:

```javascript
  const saveRes = await (await fetch("/api/room", {
    method: "PUT",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(room),
  })).json();
  if (saveRes.invalidated_sessions > 0) {
    alert(`Warning: this geometry change invalidates ${saveRes.invalidated_sessions} ` +
          `recorded training session(s). They will be excluded from training ` +
          `until re-recorded under the new layout.`);
  }
```

(Adapt to the actual surrounding code — keep the existing method/headers/body; only add the response handling.)

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/python.exe tests/test_recorder.py && .venv/Scripts/python.exe tests/test_pipeline_rssi.py`
Expected: `OK`.

- [ ] **Step 5: Commit**

```bash
git add src/server.py ui/index.html tests/test_recorder.py
git commit -m "feat: capture provenance (geometry+baseline hash) and geometry-move warning"
```

---

### Task 12: Serve the gated checkpoint (replace ungated kNN serving)

**Files:**
- Modify: `src/server.py` (replace `PositionModelRunner`, `MODEL_PATH`, `snapshot_doc`)
- Test: `tests/test_position_runner.py`

**Interfaces:**
- Consumes: `model.load_checkpoint`, `model.beats_baselines`, `model.predict_window`, `windows.Window`, `windows.build_node_image/build_node_scalars` (via `windows._window_nodes`? No — see below), `windows.geometry_hash`, `windows.load_baseline_arrays`, `pipeline.StreamState.window_items`.
- Produces: `class NeuralPositionRunner` with `infer(pipeline, room: dict | None) -> dict` returning the spec's contract:
  - `{"state": "unavailable", "unknown_reason": ...}` when: torch/model file missing, load error, `beats_baselines(eval)` false, geometry hash mismatch, model has no calibrated stream requirement issues;
  - `{"state": "unknown", "unknown_reason": ...}` when: not enough frames, presence prob in (0.3, 0.7), sigma_m > 1.5, ood over threshold;
  - `{"state": "empty", ...}` when presence prob ≤ 0.3;
  - `{"state": "single_person", "person": {"x", "y", "sigma_m", "confidence"}, ...}` otherwise.
  All responses carry `"model": {"path", "created", "beats_baselines", "eval_summary", "geometry_hash"}` when a checkpoint exists.
- The old kNN `PositionModelRunner` and `MODEL_PATH` are **removed** (kNN remains in training as baseline only). New path: `STATE_DIR / "position-net.pt"`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_position_runner.py`:

```python
"""Gate + live-window plumbing for NeuralPositionRunner, on a synthetic
checkpoint. Never a quality claim."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import (XyNorm, compute_embeddings, ood_threshold, save_checkpoint,  # noqa: E402
                   train_ensemble)
from pipeline import Pipeline  # noqa: E402
from server import NeuralPositionRunner  # noqa: E402
from windows import Window  # noqa: E402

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
    from windows import geometry_hash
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
    p = Pipeline(tmpdir / "_state_tmp2", source="live")
    rng = np.random.default_rng(1)
    for i in range(120):
        for n in (1, 2):
            p.feed(n, rng.uniform(10, 40, 64).astype(np.float32), rssi=-60)
    out = r.infer(p, ROOM)
    assert out["state"] in {"empty", "unknown", "single_person"}, out
    assert out["model"]["beats_baselines"] is True
    ckpt.unlink()


if __name__ == "__main__":
    test_gate_and_live_window()
    print("test_gate_and_live_window: OK")
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/Scripts/python.exe tests/test_position_runner.py`
Expected: FAIL `ImportError: cannot import name 'NeuralPositionRunner'`.

- [ ] **Step 3: Implement**

In `src/server.py`:

a) Replace imports: remove the `fingerprint` import block; add:

```python
from model import beats_baselines, load_checkpoint, predict_window  # noqa: E402
from windows import (WIN_S, MIN_FRAMES, Window, build_node_image,  # noqa: E402
                     build_node_scalars, geometry_hash, load_baseline_arrays)
```

b) Replace `MODEL_PATH = STATE_DIR / "fingerprint-model.json"` with `MODEL_PATH = STATE_DIR / "position-net.pt"`.

c) Delete the whole `PositionModelRunner` class and add:

```python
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

    def _live_window(self, pipeline) -> Window | None:
        baselines = pipeline.baselines  # {(node, n_sc): RoomBaseline}
        now = time.monotonic()
        per_node: dict[int, tuple] = {}
        for (node, n_sc), st in pipeline.streams.items():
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

    def infer(self, pipeline, room: dict | None) -> dict:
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
        if (pred["ood_dist"] is not None
                and pred["ood_dist"] > pred["ood_p95"]):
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
```

d) In `make_app`/`snapshot_doc`/`main`, rename the runner type and pass the room: in `snapshot_doc`, replace `doc["position"] = position_model.infer(pipeline)` with:

```python
    room_p = STATE_DIR / "room.json"
    room = json.loads(room_p.read_text()) if room_p.exists() else None
    doc["position"] = position_model.infer(pipeline, room)
```

and in `main()`: `position_model = NeuralPositionRunner(MODEL_PATH)`.

e) Add `import numpy as np` is already present; ensure `time` is imported (it is).

- [ ] **Step 4: Run all tests**

Run: `for t in tests/test_*.py; do .venv/Scripts/python.exe "$t" || exit 1; done` (Git Bash)
Expected: every test prints `OK`. Note: `tests/test_fingerprint.py` still passes — the fingerprint module remains (training baseline), only its serving is gone.

- [ ] **Step 5: Live smoke check**

```bash
bash scripts/ruview-lite.sh restart
sleep 2
curl -s http://127.0.0.1:8099/api/state | python -c "import json,sys; d=json.load(sys.stdin); print(d['position'])"
```

Expected: `{"state": "unavailable", "unknown_reason": "no trained position model ..."}` (no checkpoint exists yet) — and the server stays up.

- [ ] **Step 6: Commit**

```bash
git add src/server.py tests/test_position_runner.py
git commit -m "feat: serve gated position ensemble; retire ungated kNN serving"
```

---

### Task 13: Wire-up — train command, README, JOURNAL

**Files:**
- Modify: `scripts/ruview-lite.sh` (train_model)
- Modify: `README.md` (model sections)
- Modify: `docs/JOURNAL.md` (append entry)

**Interfaces:**
- Produces: `scripts/ruview-lite.sh train` runs experiment 04 (kNN experiment 03 stays available manually as the baseline reference).

- [ ] **Step 1: Update the train command** — in `scripts/ruview-lite.sh`, `train_model()`, replace the python invocation:

```bash
    "$PYTHON" analysis/04_train_net.py "${captures[@]}" \
      --model-out state/position-net.pt
```

and the echo below it: `echo "model ready: $ROOT/state/position-net.pt"`.

- [ ] **Step 2: Update README** — replace the "First fingerprint model" section body with:

```markdown
## Position model

The served model is a small PyTorch ensemble (see
`docs/superpowers/specs/2026-07-08-csi-position-model-design.md`). Train it
from labeled captures:

​```bash
scripts/ruview-lite.sh train
​```

The trainer runs full leave-one-session-out evaluation against dumb baselines
(majority class, anchor centroid, and the kNN fingerprint from
`analysis/03_train_fingerprint.py`) and stores the report inside the
checkpoint. **The server refuses to serve a checkpoint that does not beat
those baselines** — until then `/api/state.position` reports `unavailable`
with the reason. Moving a node or AP marker on the map invalidates previously
recorded sessions (geometry hash mismatch); the UI warns when saving.
```

(strip the `​` zero-width guards around the code fence when editing).

- [ ] **Step 3: Append a JOURNAL entry** describing: what was built (windows module, CsiNet ensemble, experiment 04, gated serving), the protocol, and the honest current status: *no model is served yet because no labeled dataset from the new location exists*. Include the exact eval numbers from running `scripts/ruview-lite.sh train` on whatever captures exist at execution time — with their protocol — or state that training was not run for lack of valid data.

- [ ] **Step 4: Full test sweep + live check**

```bash
for t in tests/test_*.py; do .venv/Scripts/python.exe "$t" || exit 1; done
bash scripts/ruview-lite.sh restart && sleep 2
curl -s http://127.0.0.1:8099/api/state | python -c "import json,sys; d=json.load(sys.stdin); print(d['position']['state'], '-', d['position'].get('unknown_reason'))"
```

Expected: all tests `OK`; position state `unavailable` with an honest reason.

- [ ] **Step 5: Commit**

```bash
git add scripts/ruview-lite.sh README.md docs/JOURNAL.md
git commit -m "feat: wire neural trainer into train command; docs + journal"
```

---

## Self-review notes (done at plan-writing time)

- **Spec coverage:** input tensor (T4), architecture+ensemble (T6–T8), losses/augment (T7), geometry/baseline versioning (T3, T5, T11), LOSO+baselines+gate (T9, T10, T12), serving contract (T12), UI warning (T11), train command+docs (T13), torch dep (T1), RSSI skew + debug-label + stale docstring fixes (T2, T3). Spec's "walking sessions" flow through `presence_label` (T3) with masked position loss (T7). No gaps found.
- **Type consistency:** `window_items` (T2) consumed in T12; `Window` (T5) consumed in T6/T8/T12; `XyNorm` (T7) consumed in T8/T10/T12; report keys `net_acc/majority_acc/knn_acc/net_median_m/centroid_median_m/knn_median_m` identical in T9 gate, T10 producer, T12 test.
- **Known judgment call:** collate slot ordering (T6) — contract pinned in the task note; the implementer must reconcile the test masks with the per-window ordering, as instructed there.
