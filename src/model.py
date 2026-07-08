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
    """Training-time augmentation (in place). Never drops a window's last node."""
    g = generator
    images, mask = batch["images"], batch["mask"]
    b, n = mask.shape
    drop = (torch.rand(b, n, generator=g) < p_node_drop) & mask
    keep_count = (mask & ~drop).sum(-1)
    drop[keep_count == 0] = False  # never drop the last node
    batch["mask"] = mask & ~drop
    sc_mask = (torch.rand(b, n, 1, 1, images.shape[-1], generator=g) < sc_drop)
    images = images.masked_fill(sc_mask, 0.0)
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
        total += float(loss.detach()) * int(rows.sum())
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
