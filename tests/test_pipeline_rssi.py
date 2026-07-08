import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import Pipeline  # noqa: E402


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
