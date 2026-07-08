"""Experiment 02 — why experiment 01 found no separation: diagnostics that
led to the verdict that the parent repo's recordings carry no usable
human-activity contrast (see JOURNAL 2026-07-08 for results + conclusions).

Four checks, each printable independently:
  authenticity  — duplicate-frame ratio, amplitude dynamics (synthetic-replay
                  detector). Result on parent recordings: 100% unique frames,
                  live dynamics => real RF, not fabricated.
  mixture       — histogram of consecutive-frame correlations. Multimodal =>
                  the stream mixes several transmitters (ADR-018 carries no
                  TX MAC, promiscuous capture).
  clusters      — greedy spectral-shape clustering (stand-in for the missing
                  TX MAC) + per-cluster motion metric.
  vitals        — the firmware's own on-device motion_energy from 'vitals'
                  lines. If even THIS doesn't separate the recordings, the
                  contrast was never captured.

Usage: ../.venv/bin/python analysis/02_recording_diagnostics.py [check ...]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from csi import decode_iq, load_streams  # noqa: E402

REC = Path(__file__).resolve().parents[2] / "data" / "recordings"
OVERNIGHT = REC / "overnight-1775217646.csi.jsonl"
PRETRAIN = REC / "pretrain-1775182186.csi.jsonl"
FILES = (("overnight", OVERNIGHT), ("pretrain", PRETRAIN))


def check_authenticity():
    for name, path in FILES:
        seen, amps = defaultdict(Counter), defaultdict(list)
        types = Counter()
        for line in open(path):
            r = json.loads(line)
            types[r.get("type")] += 1
            if "iq_hex" not in r:
                continue
            key = (r["node_id"], len(r["iq_hex"]) // 4)
            seen[key][r["iq_hex"]] += 1
            amps[key].append(np.abs(decode_iq(bytes.fromhex(r["iq_hex"]))).astype(np.float32))
        print(f"\n[{name}] line types: {dict(types)}")
        for key in sorted(seen):
            total = sum(seen[key].values())
            A = np.stack(amps[key])
            print(f"  node={key[0]} n_sc={key[1]:3d}: frames={total:6d} "
                  f"uniq={len(seen[key])/total:6.1%} amp mean={A.mean():6.2f} "
                  f"max={A.max():6.1f} mean|dAmp|={np.abs(np.diff(A, axis=0)).mean():6.3f}")


def check_mixture():
    streams = load_streams(OVERNIGHT, 600, 1800)
    for key in sorted(streams):
        if key[1] != 64 or len(streams[key].t) < 500:
            continue
        A = streams[key].amp
        cors = np.array([np.corrcoef(A[i], A[i + 1])[0, 1] for i in range(len(A) - 1)])
        hist, edges = np.histogram(cors, bins=20, range=(-1, 1))
        print(f"\n[overnight 600-1800s] node={key[0]} consecutive-frame corr "
              f"median={np.median(cors):.3f}")
        for h, e in zip(hist, edges):
            if h:
                print(f"  {e:+.2f} {'#' * max(1, int(60 * h / hist.max()))}")


def greedy_cluster(A, corr_thr=0.85, max_clusters=24):
    """Cluster frames by spectral shape — stand-in for the missing TX MAC."""
    N = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    cents, counts = [], []
    labels = np.full(len(N), -1)
    for i, x in enumerate(N):
        if cents:
            sims = np.stack(cents) @ x
            j = int(np.argmax(sims))
            if sims[j] > corr_thr:
                labels[i] = j
                cents[j] = (cents[j] * counts[j] + x) / (counts[j] + 1)
                cents[j] /= np.linalg.norm(cents[j]) + 1e-9
                counts[j] += 1
                continue
        if len(cents) < max_clusters:
            labels[i] = len(cents)
            cents.append(x.copy())
            counts.append(1)
    return labels


def check_clusters():
    for name, path, t0, t1 in (("overnight 600-1800s", OVERNIGHT, 600, 1800),
                               ("pretrain full", PRETRAIN, None, None)):
        streams = load_streams(path, t0, t1)
        for key in sorted(streams):
            if key[1] != 64 or len(streams[key].t) < 500:
                continue
            s = streams[key]
            labels = greedy_cluster(s.amp)
            sizes = sorted(Counter(labels).items(), key=lambda kv: -kv[1])
            print(f"\n[{name}] node={key[0]}: {len(sizes)} clusters "
                  f"{[f'c{l}:{n}' for l, n in sizes[:5]]}")
            for lab, n in sizes[:3]:
                sel = labels == lab
                t, A = s.t[sel], s.amp[sel]
                if len(t) < 50:
                    continue
                A = A / (A.mean(axis=1, keepdims=True) + 1e-9)
                idx = ((t - t[0]) // 2.0).astype(np.int64)
                m = [A[idx == w].std(axis=0).mean()
                     for w in np.unique(idx) if (idx == w).sum() >= 4]
                if len(m) >= 5:
                    m = np.asarray(m)
                    print(f"  c{lab} ({n} fr): motion P50={np.percentile(m,50):.4f} "
                          f"P90={np.percentile(m,90):.4f} P99={np.percentile(m,99):.4f}")


def check_vitals():
    for name, path in FILES:
        me = defaultdict(list)
        for line in open(path):
            r = json.loads(line)
            if r.get("type") == "vitals":
                me[r["node_id"]].append(r["motion_energy"])
        for node in sorted(me):
            x = np.asarray(me[node])
            print(f"[{name}] node={node} firmware motion_energy n={len(x):5d}: "
                  f"P10={np.percentile(x,10):.2f} P50={np.percentile(x,50):.2f} "
                  f"P90={np.percentile(x,90):.2f} P99={np.percentile(x,99):.2f}")


CHECKS = {"authenticity": check_authenticity, "mixture": check_mixture,
          "clusters": check_clusters, "vitals": check_vitals}

if __name__ == "__main__":
    for what in (sys.argv[1:] or CHECKS):
        print(f"\n════════ {what} ════════")
        CHECKS[what]()
