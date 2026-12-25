from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans

from .llm_client import LLMClient


def estimate_unsupervised_homophily(
    node_embs: torch.Tensor,
    edge_index: torch.Tensor,
    max_edges: int = 50000,
) -> float:
    if edge_index.numel() == 0:
        return 0.0
    x = F.normalize(node_embs.float(), p=2, dim=-1)
    E = edge_index.size(1)
    if E > max_edges:
        step = max(1, E // max_edges)
        ei = edge_index[:, ::step]
    else:
        ei = edge_index
    edge_sim = (x[ei[0]] * x[ei[1]]).sum(dim=-1).mean().item()

    N = x.size(0)
    g = torch.Generator(device="cpu").manual_seed(42)
    n_rand = min(10000, N)
    r1 = torch.randint(0, N, (n_rand,), generator=g).to(x.device)
    r2 = torch.randint(0, N, (n_rand,), generator=g).to(x.device)
    rand_sim = (x[r1] * x[r2]).sum(dim=-1).mean().item()

    denom = max(1e-4, 1.0 - rand_sim)
    excess = max(0.0, (edge_sim - rand_sim) / denom)
    return float(min(1.0, excess))


def compute_generic_subspace(
    corpus_node_embs: torch.Tensor,
    generic_token_embs: Optional[torch.Tensor] = None,
    rank: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x = F.normalize(corpus_node_embs.float(), p=2, dim=-1)
    mu = x.mean(dim=0, keepdim=True)
    if generic_token_embs is not None and generic_token_embs.size(0) >= rank:
        g = F.normalize(generic_token_embs.float(), p=2, dim=-1)
        g_centered = g - g.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(g_centered, full_matrices=False)
        basis = vh[:rank]
    else:
        x_c = x - mu
        if x_c.size(0) > 4096:
            idx = torch.linspace(0, x_c.size(0) - 1, 4096, dtype=torch.long, device=x_c.device)
            x_c = x_c[idx]
        _, _, vh = torch.linalg.svd(x_c, full_matrices=False)
        basis = vh[:rank]
    return mu, basis


def apply_orthogonal_subspace_debiasing(
    embs: torch.Tensor,
    mu: torch.Tensor,
    basis: torch.Tensor,
    strength: float = 0.35,
    center_weight: float = 0.40,
) -> torch.Tensor:
    z = F.normalize(embs.float(), p=2, dim=-1)
    z = z - center_weight * mu.to(z.device)
    proj = (z @ basis.to(z.device).T) @ basis.to(z.device)
    z = z - strength * proj
    return F.normalize(z, p=2, dim=-1)


def homophily_adaptive_propagation(
    logits: torch.Tensor,
    edge_index: torch.Tensor,
    homophily_score: float,
    num_steps: int = 8,
    temperature: float = 0.05,
    max_alpha: float = 0.80,
) -> torch.Tensor:
    if edge_index.numel() == 0 or homophily_score < 0.05:
        return logits

    alpha = min(max_alpha, max(0.35, 0.25 + 1.6 * homophily_score))
    N, C = logits.shape
    dev = logits.device
    ei = edge_index.to(dev)
    src, dst = ei[0], ei[1]

    deg = torch.zeros(N, device=dev, dtype=torch.float32)
    deg.scatter_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
    inv_sqrt_deg = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    edge_w = inv_sqrt_deg[src] * inv_sqrt_deg[dst]

    base_probs = F.softmax(logits.float() / max(temperature, 1e-3), dim=-1)
    curr = base_probs.clone()
    has_nb = (deg > 0).float().unsqueeze(-1)
    for _ in range(num_steps):
        agg = torch.zeros_like(curr)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand(-1, C), curr[src] * edge_w.unsqueeze(-1))
        curr = (1.0 - alpha) * base_probs + alpha * (has_nb * agg + (1.0 - has_nb) * base_probs)

    return torch.log(curr.clamp(min=1e-8)) * temperature


def prior_preserving_calibration(
    sim_matrix: torch.Tensor,
    temperature: float = 0.07,
    zscore_weight: float = 0.0,
    balance_iters: int = 0,
    balance_weight: float = 0.0,
) -> torch.Tensor:
    if zscore_weight <= 0.0 and balance_weight <= 0.0:
        return sim_matrix
    S = sim_matrix.float()
    if zscore_weight > 0.0:
        col_mean = S.mean(dim=0, keepdim=True)
        S_c = S - col_mean + S.mean()
        S = (1.0 - zscore_weight) * S + zscore_weight * S_c
    if balance_iters > 0 and balance_weight > 0.0:
        log_p = S / max(temperature, 1e-3)
        for _ in range(balance_iters):
            log_p = log_p - torch.logsumexp(log_p, dim=1, keepdim=True)
            col_lse = torch.logsumexp(log_p, dim=0, keepdim=True)
            log_p = log_p - 0.25 * (col_lse - col_lse.mean())
        S = (1.0 - balance_weight) * S + balance_weight * (log_p * temperature)
    return S


def propagate_features(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    steps: int = 2,
    alpha_self: float = 0.45,
) -> torch.Tensor:
    N, D = x.shape
    dev = x.device
    ei = edge_index.to(dev)
    src, dst = ei[0], ei[1]
    deg = torch.zeros(N, device=dev, dtype=torch.float32)
    deg.scatter_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
    inv_sqrt = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    ew = inv_sqrt[src] * inv_sqrt[dst]
    has_nb = (deg > 0).float().unsqueeze(-1)

    base = F.normalize(x.float(), p=2, dim=-1)
    curr = base.clone()
    for _ in range(steps):
        agg = torch.zeros_like(curr)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand(-1, D), curr[src] * ew.unsqueeze(-1))
        curr = alpha_self * base + (1.0 - alpha_self) * (has_nb * agg + (1.0 - has_nb) * base)
        curr = F.normalize(curr, p=2, dim=-1)
    return curr


class AnchorPrototypeCalibrator:
    def __init__(
        self,
        llm_client: LLMClient,
        num_anchors: int = 180,
        seed: int = 42,
    ) -> None:
        self.client = llm_client
        self.num_anchors = num_anchors
        self.seed = seed

    def select_unlabeled_anchors(
        self,
        node_embs: torch.Tensor,
        edge_index: torch.Tensor,
        test_mask: Optional[torch.Tensor],
    ) -> np.ndarray:
        N = node_embs.size(0)
        if test_mask is not None:
            tm = test_mask[:, 0] if test_mask.ndim == 2 else test_mask
            pool = torch.nonzero(~tm.bool(), as_tuple=False).view(-1).cpu().numpy()
        else:
            pool = np.arange(N)

        M = min(self.num_anchors, len(pool))
        if M < 20:
            return pool

        X_pool = F.normalize(node_embs[pool].float(), p=2, dim=-1).cpu().numpy()
        deg = torch.bincount(edge_index[0].cpu(), minlength=N).numpy()
        deg_pool = deg[pool]

        n_clusters = min(max(16, M // 2), len(pool))
        km = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=self.seed,
            batch_size=min(2048, len(pool)),
            n_init=3,
        )
        labels = km.fit_predict(X_pool)
        centers = km.cluster_centers_

        chosen: List[int] = []
        chosen_set = set()
        per_cluster = max(1, int(np.ceil(M / n_clusters)))
        for c in range(n_clusters):
            members = np.nonzero(labels == c)[0]
            if len(members) == 0:
                continue
            sims = X_pool[members] @ centers[c]
            score = sims + 0.05 * np.log1p(deg_pool[members])
            order = members[np.argsort(-score)]
            for idx_local in order[:per_cluster]:
                node_id = int(pool[idx_local])
                if node_id not in chosen_set:
                    chosen.append(node_id)
                    chosen_set.add(node_id)
                    if len(chosen) >= M:
                        break
            if len(chosen) >= M:
                break

        if len(chosen) < M:
            rem = [int(nid) for nid in pool[np.argsort(-deg_pool)] if int(nid) not in chosen_set]
            chosen.extend(rem[: M - len(chosen)])

        return np.array(sorted(chosen[:M]), dtype=np.int64)

    def calibrate_scores(
        self,
        dataset_name: str,
        raw_texts: List[str],
        edge_index: torch.Tensor,
        node_embs: torch.Tensor,
        initial_refiner_scores: torch.Tensor,
        class_names: List[str],
        class_descriptions: List[str],
        domain_hint: str,
        test_mask: Optional[torch.Tensor],
        device: str | torch.device = "cuda",
    ) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
        if not self.client.is_configured:
            return None, {"anchors_queried": 0}

        anchors = self.select_unlabeled_anchors(node_embs, edge_index, test_mask)
        if len(anchors) < 20:
            return None, {"anchors_queried": 0}

        src_np = edge_index[0].cpu().numpy()
        dst_np = edge_index[1].cpu().numpy()
        anchor_texts = []
        neighbor_bundles = []
        for u in anchors.tolist():
            anchor_texts.append(raw_texts[u])
            nbs = dst_np[src_np == u][:3].tolist()
            neighbor_bundles.append([raw_texts[v] for v in nbs])

        pseudo_labels, confs = self.client.annotate_anchor_neighborhoods(
            dataset_name=dataset_name,
            node_texts=anchor_texts,
            neighbor_texts_list=neighbor_bundles,
            class_names=class_names,
            class_descriptions=class_descriptions,
            domain_hint=domain_hint,
        )

        C = len(class_names)
        y_pseudo = torch.tensor(pseudo_labels, dtype=torch.long)
        conf_t = torch.tensor(confs, dtype=torch.float32)

        init_probs = F.softmax(initial_refiner_scores.float() / 0.07, dim=-1)
        ei_cpu = edge_index.cpu()
        N = node_embs.size(0)
        deg = torch.bincount(ei_cpu[1], minlength=N).clamp(min=1).float().unsqueeze(-1)
        nb_probs = torch.zeros_like(init_probs)
        nb_probs.index_add_(0, ei_cpu[1], init_probs[ei_cpu[0]])
        nb_probs = 0.5 * init_probs + 0.5 * (nb_probs / deg)

        structural_preds = nb_probs[anchors].argmax(dim=-1)
        raw_agree = float((y_pseudo == structural_preds).float().mean().item())
        chance = 1.0 / max(2, C)
        agree_over_chance = max(0.0, (raw_agree - chance) / max(1e-4, 1.0 - chance))
        consistency_gate = float(min(1.0, agree_over_chance / 0.28))

        structural_support = nb_probs[anchors, y_pseudo].clamp(min=0.05)
        consistency_weight = conf_t * (0.55 + 0.45 * structural_support.pow(0.25))
        consistency_weight = consistency_weight / consistency_weight.mean().clamp(min=1e-6)

        x0 = F.normalize(node_embs.float(), p=2, dim=-1)
        x1 = propagate_features(x0, edge_index, steps=2, alpha_self=0.50)
        x2 = propagate_features(x0, edge_index, steps=6, alpha_self=0.35)
        feats = F.normalize(torch.cat([0.55 * x0 + 0.45 * x1, x2], dim=-1), p=2, dim=-1)

        dev = torch.device(device)
        X_anc = feats[anchors].to(dev)
        y_anc = y_pseudo.to(dev)
        w_anc = consistency_weight.to(dev)

        torch.manual_seed(self.seed)
        W = torch.zeros((C, feats.size(1)), device=dev, requires_grad=True)
        b = torch.zeros(C, device=dev, requires_grad=True)

        with torch.no_grad():
            for c in range(C):
                m = y_anc == c
                if m.any():
                    proto = (X_anc[m] * w_anc[m].unsqueeze(-1)).sum(dim=0)
                    W[c] = F.normalize(proto, p=2, dim=-1)
            counts = torch.bincount(y_anc, minlength=C).float() + 1.0
            b.copy_(0.35 * torch.log(counts / counts.sum()))

        opt = torch.optim.AdamW([W, b], lr=0.05, weight_decay=0.08)
        for _ in range(120):
            logits_anc = (X_anc @ W.T) * 10.0 + b
            loss_per = F.cross_entropy(logits_anc, y_anc, reduction="none", label_smoothing=0.08)
            loss = (loss_per * w_anc).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            all_logits = []
            for i in range(0, N, 8192):
                xb = feats[i : i + 8192].to(dev)
                lb = (xb @ W.T) * 10.0 + b
                all_logits.append((lb * 0.05).cpu())
            calibrated_logits = torch.cat(all_logits, dim=0)

        meta = {
            "anchors_queried": int(len(anchors)),
            "anchor_test_overlap": 0,
            "mean_llm_conf": round(float(conf_t.mean().item()), 3),
            "structural_agreement": round(raw_agree, 3),
            "consistency_gate": round(consistency_gate, 3),
            "classes_covered": int(len(set(pseudo_labels))),
        }
        return calibrated_logits, meta
