import asyncio
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import DEFAULT_ROOM, make_capture  # noqa: E402
from server import TrainingJob, capture_manifest, delete_capture_file  # noqa: E402


TMP = Path(__file__).parent / "_data_mgmt_tmp"


def test_capture_manifest_and_delete():
    shutil.rmtree(TMP, ignore_errors=True)
    caps = TMP / "captures"
    caps.mkdir(parents=True)
    keep = caps / "keep-empty.jsonl"
    old = caps / "old-anchor.jsonl"
    make_capture(keep, "empty", None, [1, 2], seed=1, room=DEFAULT_ROOM)
    moved_room = DEFAULT_ROOM | {"ap": {"x": 0.0, "y": 0.0}}
    make_capture(old, "anchor", {"x": 1.0, "y": 1.0}, [1, 2], seed=2,
                 room=moved_room)

    rows = capture_manifest(caps, DEFAULT_ROOM)
    by_name = {r["name"]: r for r in rows}
    assert by_name["keep-empty.jsonl"]["label"] == "empty"
    assert by_name["keep-empty.jsonl"]["frames"] > 0
    assert by_name["keep-empty.jsonl"]["usable_for_training"] is True
    assert by_name["old-anchor.jsonl"]["usable_for_training"] is False
    assert "geometry" in by_name["old-anchor.jsonl"]["skip_reason"]

    deleted = delete_capture_file(caps, "keep-empty.jsonl", active_path=None)
    assert deleted["deleted"] == "keep-empty.jsonl"
    assert not keep.exists()
    try:
        delete_capture_file(caps, "../state/room.json", active_path=None)
        raise AssertionError("path traversal must be rejected")
    except ValueError:
        pass
    shutil.rmtree(TMP, ignore_errors=True)


def test_training_job_tracks_subprocess_status():
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    script = TMP / "fake_train.py"
    stamp = TMP / "stamp.json"
    script.write_text(
        "import json, pathlib, sys\n"
        "pathlib.Path(sys.argv[-1]).write_text(json.dumps({'ran': True}))\n"
        "print('fake trainer ok')\n")

    async def run():
        job = TrainingJob(
            root=TMP,
            python=sys.executable,
            script=script,
            model_out=TMP / "model.pt",
            extra_args=[str(stamp)],
        )
        start = await job.start([TMP / "a.jsonl"])
        assert start["state"] == "running"
        while job.status()["state"] == "running":
            await asyncio.sleep(0.01)
        status = job.status()
        assert status["state"] == "succeeded", status
        assert status["returncode"] == 0
        assert "fake trainer ok" in status["output"]
        assert json.loads(stamp.read_text())["ran"] is True

    asyncio.run(run())
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    test_capture_manifest_and_delete()
    test_training_job_tracks_subprocess_status()
    print("test_data_management: OK")
