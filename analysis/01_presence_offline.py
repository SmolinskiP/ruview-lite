"""Experiment 01 — does the statistical presence detector separate
"mixed-activity" from overnight quiet on the real 2-node recordings?

Protocol (state it, per README rule 2):
- Baseline: first 10 min of overnight-1775217646 (ASSUMED mostly empty; no
  ground truth exists — see docs/DATA-FORMAT.md). If a person moved during
  that slice the baseline inflates and results get *conservative*.
- Eval negative set: remainder of the overnight recording.
- Eval positive set: all of pretrain-1775182186 (labeled "mixed-activity").
- Features: window_features() (1 s windows), per (node, n_sc) stream.
- Report: percentiles + fraction of positive windows above the negative
  set's P95/P99 (threshold-free separation summary, not an accuracy claim).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline import RoomBaseline, window_features  # noqa: E402
from csi import load_streams  # noqa: E402

REC = Path(__file__).resolve().parents[2] / "data" / "recordings"
OVERNIGHT = REC / "overnight-1775217646.csi.jsonl"
PRETRAIN = REC / "pretrain-1775182186.csi.jsonl"
BASELINE_SLICE_S = (0.0, 600.0)
WIN_S = 1.0


def pct(a, q):
    return float(np.percentile(a, q))


def main():
    print(f"loading baseline slice {BASELINE_SLICE_S} of {OVERNIGHT.name} ...")
    base_streams = load_streams(OVERNIGHT, *BASELINE_SLICE_S)
    print(f"loading full {OVERNIGHT.name} (negatives) ...")
    night = load_streams(OVERNIGHT, t_start=BASELINE_SLICE_S[1])
    print(f"loading {PRETRAIN.name} (positives) ...")
    active = load_streams(PRETRAIN)

    for key in sorted(base_streams):
        node, n_sc = key
        bs = base_streams[key]
        if len(bs.t) < 500:
            print(f"\n=== stream node={node} n_sc={n_sc} — skipped, "
                  f"only {len(bs.t)} baseline frames ===")
            continue
        base = RoomBaseline.fit(bs.amp)
        print(f"\n=== stream node={node} n_sc={n_sc} | baseline: "
              f"{base.n_frames} frames @ {bs.rate_hz:.1f} Hz, "
              f"{int(base.mask.sum())}/{n_sc} informative SC ===")

        thr95 = thr99 = None
        for name, streams in (("overnight(rest)", night), ("mixed-activity", active)):
            s = streams.get(key)
            if s is None:
                print(f"  {name:16s}  — no frames for this stream key")
                continue
            _, motion, presz = window_features(s.t, s.amp, base, WIN_S)
            if len(motion) < 5:
                print(f"  {name:16s}  — too few windows ({len(motion)})")
                continue
            print(f"  {name:16s}  windows={len(motion):6d}  "
                  f"motion P50/P95/P99 = {pct(motion,50):5.2f}/{pct(motion,95):5.2f}/{pct(motion,99):5.2f}  "
                  f"presence_z P50/P95/P99 = {pct(presz,50):5.2f}/{pct(presz,95):5.2f}/{pct(presz,99):5.2f}")
            if name == "overnight(rest)":
                thr95 = {"motion": pct(motion, 95), "presz": pct(presz, 95)}
                thr99 = {"motion": pct(motion, 99), "presz": pct(presz, 99)}
            elif thr95 is not None:
                sep95_m = float((motion > thr95["motion"]).mean())
                sep99_m = float((motion > thr99["motion"]).mean())
                sep95_z = float((presz > thr95["presz"]).mean())
                sep99_z = float((presz > thr99["presz"]).mean())
                print(f"  separation: motion>{thr95['motion']:.2f} (night P95): {sep95_m:5.1%}"
                      f" | >{thr99['motion']:.2f} (P99): {sep99_m:5.1%}")
                print(f"              presz >{thr95['presz']:.2f} (night P95): {sep95_z:5.1%}"
                      f" | >{thr99['presz']:.2f} (P99): {sep99_z:5.1%}")


if __name__ == "__main__":
    main()
