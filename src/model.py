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
    """Pad a list of Windows into batch tensors.

    Slots are per-window, ordered by node_index, padding at the tail; node
    ids missing from node_index (unknown to the model) are dropped.
    """
    known = [sorted((nid for nid in w.nodes if nid in node_index),
                    key=lambda x: node_index[x]) for w in batch]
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
        for j, nid in enumerate(known[i]):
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
