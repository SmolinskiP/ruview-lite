"""End-to-end plumbing test for analysis/04 in --quick mode on synthetic
captures. Verifies the pipeline runs and the checkpoint carries the eval
report — it makes NO claim about model quality (README rule 1)."""
import json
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
    out.unlink()
    room_path.unlink()
    for c in caps:
        Path(c).unlink()


if __name__ == "__main__":
    test_quick_train()
    print("test_quick_train: OK")
