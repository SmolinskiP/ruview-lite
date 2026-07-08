import json
import shutil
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
    shutil.rmtree(tmpdir)


if __name__ == "__main__":
    test_capture_start_provenance()
    print("test_capture_start_provenance: OK")
