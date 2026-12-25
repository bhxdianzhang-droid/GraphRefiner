from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import GCNConv


class GraphMAEBaseline(nn.Module):
    def __init__(self, in_dim: int = 768, hidden_dim: int = 256) -> None:
        super().__init__()
        self.enc1 = GCNConv(in_dim, hidden_dim)
        self.enc2 = GCNConv(hidden_dim, hidden_dim)
        self.dec = GCNConv(hidden_dim, in_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, in_dim))

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.enc1(x, edge_index))
        return F.normalize(self.enc2(h, edge_index), p=2, dim=-1)

    def fit_and_embed(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        epochs: int = 40,
        lr: float = 1e-3,
        mask_rate: float = 0.5,
        device: str | torch.device = "cuda",
        seed: int = 42,
    ) -> torch.Tensor:
        torch.manual_seed(seed)
        dev = torch.device(device)
        self.to(dev)
        x_d = F.normalize(x.float().to(dev), p=2, dim=-1)
        ei_d = edge_index.to(dev)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)

        self.train()
        for _ in range(epochs):
            m = torch.rand(x_d.size(0), device=dev) < mask_rate
            x_masked = x_d.clone()
            x_masked[m] = self.mask_token
            z = self.encode(x_masked, ei_d)
            recon = F.normalize(self.dec(z, ei_d), p=2, dim=-1)
            loss = (1.0 - (recon[m] * x_d[m]).sum(dim=-1)).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        self.eval()
        with torch.no_grad():
            z = self.encode(x_d, ei_d)
            return F.normalize(self.dec(z, ei_d), p=2, dim=-1).cpu()


def evaluate_zero_shot_accuracy(
    scores: torch.Tensor,
    labels: torch.Tensor,
    eval_indices: np.ndarray,
) -> float:
    preds = scores[eval_indices].argmax(dim=-1).cpu().numpy()
    y_true = labels[eval_indices].cpu().numpy()
    return float((preds == y_true).mean() * 100.0)


def _common_neighbor_jaccard(
    mp_edge_index: torch.Tensor,
    edges: torch.Tensor,
    num_nodes: int,
) -> np.ndarray:
    adj: List[set] = [set() for _ in range(num_nodes)]
    src = mp_edge_index[0].numpy()
    dst = mp_edge_index[1].numpy()
    for a, b in zip(src.tolist(), dst.tolist()):
        adj[a].add(b)
    scores = np.zeros(len(edges), dtype=np.float32)
    e_np = edges.numpy()
    for i, (u, v) in enumerate(e_np):
        nu, nv = adj[u], adj[v]
        if not nu or not nv:
            continue
        inter = len(nu.intersection(nv))
        if inter > 0:
            union = len(nu) + len(nv) - inter
            scores[i] = inter / max(1, union)
    return scores


def _link_calibration_features(
    g_emb: torch.Tensor,
    d_emb: torch.Tensor,
    edges: torch.Tensor,
    jacc: np.ndarray,
    use_structural_prior: bool,
) -> torch.Tensor:
    u_g, v_g = g_emb[edges[:, 0]], g_emb[edges[:, 1]]
    u_d, v_d = d_emb[edges[:, 0]], d_emb[edges[:, 1]]
    sim_g = (u_g * v_g).sum(dim=-1)
    sim_d = (u_d * v_d).sum(dim=-1)
    l2_neg = -((u_d - v_d).pow(2).sum(dim=-1).sqrt())
    s_prior = torch.tensor(jacc if use_structural_prior else np.zeros_like(jacc), dtype=torch.float32)
    return torch.stack([sim_g, sim_d, l2_neg, s_prior], dim=-1)


def evaluate_link_prediction_shots(
    global_embs: torch.Tensor,
    disc_embs: torch.Tensor,
    split: Dict[str, torch.Tensor],
    num_nodes: int,
    shots: Tuple[int, ...] = (0, 1, 3, 5),
    fusion_lambda: float = 0.6,
    use_structural_prior: bool = True,
    lr: float = 1e-3,
    epochs: int = 100,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> Dict[str, float]:
    dev = torch.device(device)
    g_emb = F.normalize(global_embs.float(), p=2, dim=-1)
    d_emb = F.normalize(disc_embs.float(), p=2, dim=-1)

    test_pos = split["test_pos"]
    test_neg = split["test_neg"]
    test_edges = torch.cat([test_pos, test_neg], dim=0)
    y_test = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])

    jacc_test = _common_neighbor_jaccard(split["mp_edge_index"], test_edges, num_nodes)
    x_te_all = _link_calibration_features(g_emb, d_emb, test_edges, jacc_test, use_structural_prior)

    zero_shot_score = (
        fusion_lambda * x_te_all[:, 0]
        + (1.0 - fusion_lambda) * x_te_all[:, 1]
        + (0.35 * x_te_all[:, 3] if use_structural_prior else 0.0)
    ).numpy()

    results: Dict[str, float] = {}
    for k in shots:
        if k == 0:
            auc = float(roc_auc_score(y_test, zero_shot_score) * 100.0)
            results["0-shot"] = round(auc, 2)
            continue

        torch.manual_seed(seed + k)
        tr_pos = split["train_pos"][:k]
        tr_neg = split["train_neg"][:k]
        tr_edges = torch.cat([tr_pos, tr_neg], dim=0)
        y_tr = torch.cat([torch.ones(len(tr_pos)), torch.zeros(len(tr_neg))]).to(dev)

        jacc_tr = _common_neighbor_jaccard(split["mp_edge_index"], tr_edges, num_nodes)
        x_tr = _link_calibration_features(g_emb, d_emb, tr_edges, jacc_tr, use_structural_prior).to(dev)
        x_te = x_te_all.to(dev)

        lin = nn.Linear(4, 1).to(dev)
        with torch.no_grad():
            lin.weight.copy_(
                torch.tensor(
                    [[fusion_lambda * 4.0, (1.0 - fusion_lambda) * 4.0, 0.25, 2.0 if use_structural_prior else 0.0]],
                    device=dev,
                )
            )
            lin.bias.zero_()
        mlp = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1)).to(dev)
        nn.init.zeros_(mlp[-1].weight)
        nn.init.zeros_(mlp[-1].bias)

        opt = torch.optim.AdamW(list(lin.parameters()) + list(mlp.parameters()), lr=lr, weight_decay=5e-2)
        for _ in range(epochs):
            logits = (lin(x_tr) + 0.25 * mlp(x_tr)).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y_tr)
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            final_score = (lin(x_te) + 0.25 * mlp(x_te)).squeeze(-1).cpu().numpy()

        auc = float(roc_auc_score(y_test, final_score) * 100.0)
        results[f"{k}-shot"] = round(auc, 2)

    return results
