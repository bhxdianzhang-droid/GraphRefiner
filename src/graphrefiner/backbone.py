from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from transformers import AutoModel, AutoTokenizer


@dataclass
class TextAttentionOutput:
    global_emb: torch.Tensor
    token_embs: torch.Tensor
    attention_mask: torch.Tensor
    layer_attentions: torch.Tensor
    layer_global_norms: torch.Tensor
    input_ids: torch.Tensor
    tokens_list: List[List[str]]


class TextEncoderWrapper(nn.Module):
    def __init__(
        self,
        model_path: str | Path,
        device: str | torch.device = "cuda",
        max_length: int = 256,
        pooling: str = "auto",
    ) -> None:
        super().__init__()
        self.model_path = str(model_path)
        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModel.from_pretrained(self.model_path, attn_implementation="eager")
        self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.hidden_size = int(self.model.config.hidden_size)
        self.num_layers = int(self.model.config.num_hidden_layers)
        lower_name = self.model_path.lower()
        if pooling == "auto":
            self.pooling = "cls" if "bge" in lower_name else "mean"
        else:
            self.pooling = pooling
        self.use_query_prefix = "e5" in lower_name

    def _format_texts(self, texts: List[str], prefix_mode: str = "passage") -> List[str]:
        if not self.use_query_prefix:
            return texts
        pref = "query: " if prefix_mode == "query" else "passage: "
        return [t if t.startswith(("query: ", "passage: ")) else f"{pref}{t}" for t in texts]

    def _pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            emb = last_hidden[:, 0]
        else:
            mask = attention_mask.unsqueeze(-1).float()
            emb = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return F.normalize(emb, p=2, dim=-1)

    @torch.no_grad()
    def encode_texts(
        self,
        texts: List[str],
        batch_size: int = 128,
        prefix_mode: str = "passage",
        max_length: Optional[int] = None,
    ) -> torch.Tensor:
        formatted = self._format_texts(texts, prefix_mode=prefix_mode)
        ml = max_length or self.max_length
        outs: List[torch.Tensor] = []
        use_amp = self.device.type == "cuda"
        for i in range(0, len(formatted), batch_size):
            batch = formatted[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=ml,
                return_tensors="pt",
            ).to(self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = self.model(**enc)
                emb = self._pool(out.last_hidden_state.float(), enc["attention_mask"])
            outs.append(emb.cpu())
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def encode_with_attentions(
        self,
        texts: List[str],
        prefix_mode: str = "query",
        max_length: Optional[int] = None,
    ) -> TextAttentionOutput:
        formatted = self._format_texts(texts, prefix_mode=prefix_mode)
        ml = max_length or self.max_length
        enc = self.tokenizer(
            formatted,
            padding=True,
            truncation=True,
            max_length=ml,
            return_tensors="pt",
        ).to(self.device)

        out = self.model(
            **enc,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
        )
        attns = out.attentions
        hidden_states = out.hidden_states
        mask = enc["attention_mask"]
        B, S = mask.shape
        L = len(attns)

        seq_lens = mask.sum(dim=1) - 1
        batch_idx = torch.arange(B, device=self.device)

        layer_attns = []
        layer_norms = []
        for l_idx in range(L):
            a_l = attns[l_idx].mean(dim=1)
            a_cls = a_l[:, 0, :]
            a_eot = a_l[batch_idx, seq_lens, :]
            a_global = 0.5 * (a_cls + a_eot)
            a_global = a_global * mask.float()
            a_global = a_global / a_global.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            layer_attns.append(a_global)

            h_l = hidden_states[l_idx + 1]
            h_eot = 0.5 * (h_l[:, 0, :] + h_l[batch_idx, seq_lens, :])
            layer_norms.append(h_eot.norm(p=2, dim=-1))

        layer_attns_t = torch.stack(layer_attns, dim=1)
        layer_norms_t = torch.stack(layer_norms, dim=1)
        global_emb = self._pool(out.last_hidden_state.float(), mask)
        tokens_list = [self.tokenizer.convert_ids_to_tokens(ids.tolist()) for ids in enc["input_ids"]]

        return TextAttentionOutput(
            global_emb=global_emb,
            token_embs=out.last_hidden_state.float(),
            attention_mask=mask,
            layer_attentions=layer_attns_t,
            layer_global_norms=layer_norms_t,
            input_ids=enc["input_ids"],
            tokens_list=tokens_list,
        )

    @torch.no_grad()
    def encode_with_masked_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mask_positions: torch.Tensor,
        mode: str = "mask_token",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ids = input_ids.clone().to(self.device)
        amask = attention_mask.clone().to(self.device)
        mpos = mask_positions.bool().to(self.device)

        if mode == "mask_token" and self.tokenizer.mask_token_id is not None:
            ids[mpos] = self.tokenizer.mask_token_id
        else:
            amask = amask.masked_fill(mpos, 0)
            amask[:, 0] = 1

        out = self.model(
            input_ids=ids,
            attention_mask=amask,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
        )
        B = amask.shape[0]
        seq_lens = attention_mask.to(self.device).sum(dim=1) - 1
        batch_idx = torch.arange(B, device=self.device)
        layer_attns = []
        for a_l_raw in out.attentions:
            a_l = a_l_raw.mean(dim=1)
            a_g = 0.5 * (a_l[:, 0, :] + a_l[batch_idx, seq_lens, :])
            a_g = a_g * attention_mask.to(self.device).float()
            a_g = a_g / a_g.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            layer_attns.append(a_g)
        global_emb = self._pool(out.last_hidden_state.float(), amask)
        return global_emb, torch.stack(layer_attns, dim=1)


class GATGraphEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 256,
        out_dim: int = 768,
        heads: int = 8,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        head_dim = hidden_dim // heads
        self.conv1 = GATConv(hidden_dim, head_dim, heads=heads, dropout=dropout, add_self_loops=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GATConv(hidden_dim, head_dim, heads=heads, dropout=dropout, add_self_loops=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.conv3 = GATConv(hidden_dim, head_dim, heads=heads, dropout=dropout, add_self_loops=True)
        self.norm3 = nn.LayerNorm(hidden_dim)

        self.edge_attn_q = nn.Linear(hidden_dim, 64, bias=False)
        self.edge_attn_k = nn.Linear(hidden_dim, 64, bias=False)

        self.out_proj = nn.Linear(hidden_dim, out_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.nb_logit = nn.Parameter(torch.tensor(-0.4))
        self.res_scale = nn.Parameter(torch.tensor(0.05))
        self.dropout = nn.Dropout(dropout)

    def _space_preserving_agg(
        self,
        x_norm: torch.Tensor,
        h_256: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return x_norm
        N, D = x_norm.shape
        src, dst = edge_index[0], edge_index[1]

        q = F.normalize(self.edge_attn_q(h_256), p=2, dim=-1)
        k = F.normalize(self.edge_attn_k(h_256), p=2, dim=-1)
        sem_sim = (x_norm[dst] * x_norm[src]).sum(dim=-1)
        gat_sim = (q[dst] * k[src]).sum(dim=-1)
        w = torch.sigmoid(3.0 * (0.6 * sem_sim + 0.4 * gat_sim))

        w_sum = torch.zeros(N, device=x_norm.device, dtype=x_norm.dtype)
        w_sum.scatter_add_(0, dst, w)
        agg = torch.zeros_like(x_norm)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand(-1, D), x_norm[src] * w.unsqueeze(-1))
        has_nb = (w_sum > 1e-6).float().unsqueeze(-1)
        nb_mean = agg / w_sum.clamp(min=1e-6).unsqueeze(-1)
        return has_nb * nb_mean + (1.0 - has_nb) * x_norm

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        h = self.in_proj(x_norm)
        h = self.norm1(h + self.dropout(F.gelu(self.conv1(h, edge_index))))
        h = self.norm2(h + self.dropout(F.gelu(self.conv2(h, edge_index))))
        h = self.norm3(h + self.dropout(F.gelu(self.conv3(h, edge_index))))

        nb_1 = self._space_preserving_agg(x_norm, h, edge_index)
        nb_2 = self._space_preserving_agg(nb_1, h, edge_index)
        nb_w = torch.sigmoid(self.nb_logit).clamp(min=0.15, max=0.60)
        manifold_fused = (1.0 - nb_w) * x_norm + nb_w * (0.65 * nb_1 + 0.35 * nb_2)
        adapter = torch.tanh(self.res_scale) * 0.15 * self.out_proj(h)
        return F.normalize(manifold_fused + adapter, p=2, dim=-1)

    def encode_256(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        h = self.in_proj(x_norm)
        h = self.norm1(h + F.gelu(self.conv1(h, edge_index)))
        h = self.norm2(h + F.gelu(self.conv2(h, edge_index)))
        h = self.norm3(h + F.gelu(self.conv3(h, edge_index)))
        return F.normalize(h, p=2, dim=-1)


def symmetric_contrastive_loss(
    v_cls: torch.Tensor,
    t_eot: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    v = F.normalize(v_cls, p=2, dim=-1)
    t = F.normalize(t_eot, p=2, dim=-1)
    logits = (v @ t.T) / temperature
    labels = torch.arange(v.size(0), device=v.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def build_neighborhood_summary_targets(
    node_text_embs: torch.Tensor,
    edge_index: torch.Tensor,
    alpha_self: float = 0.55,
    steps: int = 1,
) -> torch.Tensor:
    N, D = node_text_embs.shape
    x = F.normalize(node_text_embs.float(), p=2, dim=-1)
    src, dst = edge_index[0], edge_index[1]
    deg = torch.zeros(N, device=x.device, dtype=x.dtype)
    deg.scatter_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
    inv_deg = 1.0 / deg.clamp(min=1.0)

    curr = x
    for _ in range(steps):
        agg = torch.zeros_like(curr)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand(-1, D), curr[src])
        agg = agg * inv_deg.unsqueeze(-1)
        has_nb = (deg > 0).float().unsqueeze(-1)
        curr = alpha_self * x + (1.0 - alpha_self) * (has_nb * agg + (1.0 - has_nb) * x)
        curr = F.normalize(curr, p=2, dim=-1)
    return curr


def pretrain_graph_encoder(
    source_graphs: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    in_dim: int = 768,
    hidden_dim: int = 256,
    epochs: int = 35,
    batch_size: int = 1024,
    lr: float = 1e-3,
    temperature: float = 0.07,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> Tuple[GATGraphEncoder, Dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    encoder = GATGraphEncoder(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=in_dim).to(dev)
    opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    prepared = []
    for x_cpu, ei_cpu, sum_cpu in source_graphs:
        x_d = x_cpu.to(dev)
        ei_d = ei_cpu.to(dev)
        if sum_cpu is None:
            t_d = build_neighborhood_summary_targets(x_d, ei_d, alpha_self=0.55, steps=1)
        else:
            t_d = F.normalize(sum_cpu.to(dev), p=2, dim=-1)
        prepared.append((x_d, ei_d, t_d))

    final_loss = 0.0
    encoder.train()
    for _ in range(epochs):
        ep_loss = 0.0
        n_steps = 0
        for x_d, ei_d, t_d in prepared:
            N = x_d.size(0)
            keep_mask = torch.rand(ei_d.size(1), device=dev) > 0.15
            ei_aug = ei_d[:, keep_mask] if keep_mask.sum() > 0 else ei_d
            x_aug = F.normalize(x_d + 0.02 * torch.randn_like(x_d), p=2, dim=-1)

            v_all = encoder(x_aug, ei_aug)
            perm = torch.randperm(N, device=dev)
            max_batches = min(8, max(1, math.ceil(N / batch_size)))
            for b in range(max_batches):
                idx = perm[b * batch_size : (b + 1) * batch_size]
                if idx.numel() < 32:
                    continue
                loss = symmetric_contrastive_loss(v_all[idx], t_d[idx], temperature=temperature)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                n_steps += 1
                if b + 1 < max_batches:
                    v_all = encoder(x_aug, ei_aug)
        sched.step()
        final_loss = ep_loss / max(1, n_steps)

    encoder.eval()
    return encoder, {"final_contrastive_loss": round(final_loss, 4), "epochs": epochs}
