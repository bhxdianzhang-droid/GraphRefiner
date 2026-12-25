from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import TextAttentionOutput, TextEncoderWrapper
from .calibration import (
    apply_orthogonal_subspace_debiasing,
    compute_generic_subspace,
    estimate_unsupervised_homophily,
    homophily_adaptive_propagation,
    prior_preserving_calibration,
)

_SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]", "[MASK]", "[UNK]", "<s>", "</s>", "<pad>", "<unk>"}
_PUNCT_RE = re.compile(r"^[\W_]+$")

_TEMPLATE_GENERIC_WORDS = {
    "the", "of", "and", "in", "to", "a", "an", "is", "are", "was", "were", "be", "been",
    "for", "with", "on", "at", "by", "from", "as", "this", "that", "these", "those", "it",
    "its", "we", "our", "they", "their", "i", "my", "you", "your", "or", "but", "not", "can",
    "has", "have", "had", "also", "used", "using", "use", "one", "two", "such", "into", "about",
    "paper", "research", "study", "method", "methods", "approach", "propose", "proposed", "present",
    "show", "results", "based", "area", "belongs", "belong", "category", "article", "product",
    "book", "item", "profile", "account", "user", "users", "good", "great", "very", "just",
    "bought", "price", "well", "really", "would", "like", "make", "more", "most", "some", "other",
}


@dataclass
class GraphRefinerConfig:
    attention_percentile: float = 70.0
    freq_threshold: float = 0.01
    fusion_lambda: float = 0.6
    top_k: int = 100
    num_heads: int = 8
    temperature: float = 0.07
    enable_token_decomposition: bool = True
    enable_adaptive_modulation: bool = True
    enable_discriminative_reasoning: bool = True
    enable_two_stage_retrieval: bool = True
    enable_soft_reencode: bool = True
    enable_subspace_debiasing: bool = False
    subspace_rank: int = 3
    subspace_strength: float = 0.35
    enable_homophily_propagation: bool = False
    propagation_steps: int = 8
    propagation_max_alpha: float = 0.80
    enable_prior_calibration: bool = False
    prior_zscore_weight: float = 0.0
    prior_balance_weight: float = 0.0
    enable_node_text_refinement: bool = True


def _normalize_subword(tok: str) -> str:
    t = tok.strip()
    if t.startswith("##"):
        t = t[2:]
    if t.startswith(("Ġ", "▁")):
        t = t[1:]
    return t.lower()


class TokenDecomposer:
    def __init__(
        self,
        attention_percentile: float = 70.0,
        freq_threshold: float = 0.01,
    ) -> None:
        self.attention_percentile = attention_percentile
        self.freq_threshold = freq_threshold
        self.term_freq: Dict[str, float] = {}
        self.doc_freq: Dict[str, float] = {}
        self.total_docs: int = 0
        self._vocab_freq_cache: Dict[int, torch.Tensor] = {}
        self._special_mask_cache: Dict[int, torch.Tensor] = {}

    def fit_corpus_frequencies(self, texts: List[str], max_docs: int = 25000) -> "TokenDecomposer":
        if len(texts) > max_docs:
            step = max(1, len(texts) // max_docs)
            sample = texts[::step][:max_docs]
        else:
            sample = texts
        tf_counts: Counter = Counter()
        df_counts: Counter = Counter()
        total_tokens = 0
        word_re = re.compile(r"[a-zA-Z0-9]+")
        for t in sample:
            ws = word_re.findall(t.lower())
            tf_counts.update(ws)
            df_counts.update(set(ws))
            total_tokens += len(ws)
        n = max(1, len(sample))
        total_tokens = max(1, total_tokens)
        self.total_docs = n
        self.term_freq = {w: c / total_tokens for w, c in tf_counts.items()}
        self.doc_freq = {w: c / n for w, c in df_counts.items()}
        self._vocab_freq_cache.clear()
        return self

    def token_frequency(self, token: str) -> float:
        if token in _SPECIAL_TOKENS:
            return 1.0
        w = _normalize_subword(token)
        if not w or _PUNCT_RE.match(w):
            return 1.0
        tf = self.term_freq.get(w, 0.0)
        df = self.doc_freq.get(w, 0.0)
        if w in _TEMPLATE_GENERIC_WORDS:
            return max(tf, min(1.0, 0.015 + 0.25 * df))
        if df > 0.35:
            return max(tf, 0.02 * df)
        return tf

    def _get_vocab_tables(self, tokenizer, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        tid = id(tokenizer)
        if tid not in self._vocab_freq_cache:
            vocab_size = max(int(getattr(tokenizer, "vocab_size", 32000)), len(tokenizer)) + 16
            freq_arr = np.zeros(vocab_size, dtype=np.float32)
            spec_arr = np.zeros(vocab_size, dtype=np.bool_)
            special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
            vocab = tokenizer.get_vocab()
            for tok_str, idx in vocab.items():
                if idx >= vocab_size:
                    continue
                if idx in special_ids or tok_str in _SPECIAL_TOKENS:
                    freq_arr[idx] = 1.0
                    spec_arr[idx] = True
                else:
                    freq_arr[idx] = self.token_frequency(tok_str)
            self._vocab_freq_cache[tid] = torch.from_numpy(freq_arr)
            self._special_mask_cache[tid] = torch.from_numpy(spec_arr)
        return self._vocab_freq_cache[tid].to(device), self._special_mask_cache[tid].to(device)

    def decompose(self, attn_out: TextAttentionOutput, tokenizer=None) -> Dict[str, torch.Tensor]:
        gamma = attn_out.layer_global_norms.unsqueeze(-1)
        alpha = (gamma * attn_out.layer_attentions).sum(dim=1) / gamma.sum(dim=1).clamp(min=1e-8)

        B, S = alpha.shape
        dev = alpha.device
        mask = attn_out.attention_mask.bool()

        if tokenizer is not None:
            v_freq, v_spec = self._get_vocab_tables(tokenizer, dev)
            ids_clamped = attn_out.input_ids.clamp(min=0, max=v_freq.size(0) - 1)
            freq_scores = v_freq[ids_clamped]
            is_special = v_spec[ids_clamped]
        else:
            freq_scores = torch.zeros((B, S), dtype=torch.float32, device=dev)
            is_special = torch.zeros((B, S), dtype=torch.bool, device=dev)
            for b in range(B):
                for i, tok in enumerate(attn_out.tokens_list[b]):
                    freq_scores[b, i] = self.token_frequency(tok)
                    if tok in _SPECIAL_TOKENS:
                        is_special[b, i] = True

        valid_content = mask & (~is_special)
        if S > 3 and tokenizer is not None:
            for b in range(B):
                toks = attn_out.tokens_list[b]
                if len(toks) > 2 and _normalize_subword(toks[1]) in {"query", "passage"}:
                    valid_content[b, 1] = False
                    if _normalize_subword(toks[2]) == ":":
                        valid_content[b, 2] = False

        q = float(self.attention_percentile) / 100.0
        alpha_for_q = alpha.masked_fill(~valid_content, float("nan"))
        tau_t = torch.nanquantile(alpha_for_q.float(), q, dim=1, keepdim=True)
        tau_t = torch.nan_to_num(tau_t, nan=0.0)

        t_gen_mask = valid_content & (alpha >= tau_t)
        t_disc_mask = valid_content & (alpha < tau_t)
        t_dom_mask = t_gen_mask & (freq_scores > self.freq_threshold)
        t_preserved_mask = valid_content & (~t_dom_mask)

        empty_pres = ~t_preserved_mask.any(dim=1)
        if empty_pres.any():
            for b in torch.nonzero(empty_pres, as_tuple=False).view(-1).tolist():
                v_idx = torch.nonzero(valid_content[b], as_tuple=False).view(-1)
                if v_idx.numel() > 0:
                    best = v_idx[freq_scores[b, v_idx].argmin()]
                    t_dom_mask[b, best] = False
                    t_preserved_mask[b, best] = True
                    t_disc_mask[b, best] = True

        return {
            "alpha": alpha,
            "t_gen_mask": t_gen_mask,
            "t_disc_mask": t_disc_mask,
            "t_dom_mask": t_dom_mask,
            "t_preserved_mask": t_preserved_mask,
            "freq_scores": freq_scores,
        }


class AdaptiveSemanticModulator:
    def compute_density(self, decomp: Dict[str, torch.Tensor]) -> torch.Tensor:
        n_pres = decomp["t_preserved_mask"].float().sum(dim=-1)
        n_dom = decomp["t_dom_mask"].float().sum(dim=-1)
        total = (n_pres + n_dom).clamp(min=1.0)
        return (n_pres / total).clamp(min=0.10, max=0.95)

    def modulate(
        self,
        attn_out: TextAttentionOutput,
        decomp: Dict[str, torch.Tensor],
        enable_adaptive: bool = True,
        soft_reencode_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rho = self.compute_density(decomp)
        suppress = (1.0 - rho) if enable_adaptive else torch.full_like(rho, 0.5)

        tok_embs = attn_out.token_embs
        dom_m = decomp["t_dom_mask"].float().unsqueeze(-1)
        pres_m = decomp["t_preserved_mask"].float().unsqueeze(-1)

        weights = suppress.view(-1, 1, 1) * dom_m + pres_m
        denom = weights.sum(dim=1).clamp(min=1e-6)
        t_a = F.normalize((weights * tok_embs).sum(dim=1) / denom, p=2, dim=-1)

        if soft_reencode_emb is not None:
            re_w = (0.35 + 0.30 * rho).unsqueeze(-1)
            t_a = F.normalize((1.0 - re_w) * t_a + re_w * F.normalize(soft_reencode_emb, p=2, dim=-1), p=2, dim=-1)

        return t_a, rho


class DiscriminativeSimilarityReasoner(nn.Module):
    def __init__(self, hidden_dim: int = 768, num_heads: int = 8) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

    def _multihead_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Lq, D = q.shape
        Lk = k.size(1)
        H = self.num_heads
        Dh = self.head_dim

        qh = F.normalize(q.view(B, Lq, H, Dh).transpose(1, 2), p=2, dim=-1)
        kh = F.normalize(k.view(B, Lk, H, Dh).transpose(1, 2), p=2, dim=-1)
        vh = v.view(B, Lk, H, Dh).transpose(1, 2)

        scores = torch.matmul(qh, kh.transpose(-2, -1)) * math.sqrt(Dh)
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask.unsqueeze(1).unsqueeze(2), -1e4)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, vh)
        return out.transpose(1, 2).contiguous().view(B, Lq, D)

    @torch.no_grad()
    def build_discriminative_token(
        self,
        t_a: torch.Tensor,
        token_embs: torch.Tensor,
        disc_mask: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        B = token_embs.size(0)
        dev = t_a.device

        inv_w = (1.0 / (alpha.clamp(min=1e-4) + 0.02)) * disc_mask.float()
        inv_sum = inv_w.sum(dim=-1, keepdim=True)
        r_init = torch.where(
            inv_sum > 1e-6,
            (inv_w.unsqueeze(-1) * token_embs).sum(dim=1) / inv_sum.clamp(min=1e-6),
            t_a,
        )
        r_init = F.normalize(0.5 * r_init + 0.5 * t_a, p=2, dim=-1)

        seq = torch.cat([r_init.unsqueeze(1), t_a.unsqueeze(1), token_embs], dim=1)
        seq_mask = torch.cat([torch.ones((B, 2), dtype=torch.bool, device=dev), disc_mask.bool()], dim=1)

        self_out = self._multihead_attn(seq[:, :1, :], seq, seq, key_mask=seq_mask)
        t_r = F.normalize(0.5 * r_init + 0.5 * F.normalize(self_out[:, 0, :], p=2, dim=-1), p=2, dim=-1)

        kv = torch.cat([t_a.unsqueeze(1), token_embs], dim=1)
        kv_mask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), disc_mask.bool()], dim=1)
        cross_out = self._multihead_attn(t_r.unsqueeze(1), kv, kv, key_mask=kv_mask)
        return F.normalize(0.5 * t_r + 0.5 * F.normalize(cross_out[:, 0, :], p=2, dim=-1), p=2, dim=-1)


class GraphRefinerFramework:
    def __init__(
        self,
        text_encoder: TextEncoderWrapper,
        config: Optional[GraphRefinerConfig] = None,
    ) -> None:
        self.text_encoder = text_encoder
        self.cfg = config or GraphRefinerConfig()
        self.decomposer = TokenDecomposer(
            attention_percentile=self.cfg.attention_percentile,
            freq_threshold=self.cfg.freq_threshold,
        )
        self.modulator = AdaptiveSemanticModulator()
        self.reasoner = DiscriminativeSimilarityReasoner(
            hidden_dim=text_encoder.hidden_size,
            num_heads=self.cfg.num_heads,
        )
        self.generic_token_bank: Optional[torch.Tensor] = None

    def fit_corpus(self, corpus_texts: List[str]) -> "GraphRefinerFramework":
        self.decomposer.fit_corpus_frequencies(corpus_texts)
        return self

    def encode_calibrated_texts(
        self,
        texts: List[str],
        prefix_mode: str = "query",
        collect_generic_bank: bool = False,
        batch_size: int = 64,
    ) -> Dict[str, torch.Tensor]:
        t_eots, t_as, t_rs, rhos, dom_ratios = [], [], [], [], []
        gen_embs_list = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            attn_out = self.text_encoder.encode_with_attentions(batch, prefix_mode=prefix_mode)

            if not self.cfg.enable_token_decomposition:
                t_eot = attn_out.global_emb
                t_a = t_eot.clone()
                rho = torch.full((t_eot.size(0),), 0.5, device=t_eot.device)
                if self.cfg.enable_discriminative_reasoning:
                    all_m = attn_out.attention_mask.bool()
                    t_hat_r = self.reasoner.build_discriminative_token(
                        t_a, attn_out.token_embs, all_m, attn_out.layer_attentions.mean(dim=1)
                    )
                else:
                    t_hat_r = t_a
                dom_ratio = torch.zeros_like(rho)
            else:
                decomp = self.decomposer.decompose(attn_out, tokenizer=self.text_encoder.tokenizer)
                soft_emb = None
                if self.cfg.enable_soft_reencode and decomp["t_dom_mask"].any():
                    soft_emb, _ = self.text_encoder.encode_with_masked_tokens(
                        attn_out.input_ids,
                        attn_out.attention_mask,
                        decomp["t_dom_mask"],
                        mode="drop_attn",
                    )

                t_a, rho = self.modulator.modulate(
                    attn_out,
                    decomp,
                    enable_adaptive=self.cfg.enable_adaptive_modulation,
                    soft_reencode_emb=soft_emb,
                )

                if self.cfg.enable_discriminative_reasoning:
                    t_hat_r = self.reasoner.build_discriminative_token(
                        t_a,
                        attn_out.token_embs,
                        decomp["t_preserved_mask"],
                        decomp["alpha"],
                    )
                else:
                    t_hat_r = t_a

                t_eot = attn_out.global_emb
                n_dom = decomp["t_dom_mask"].float().sum(dim=-1)
                n_tot = (decomp["t_dom_mask"].float() + decomp["t_preserved_mask"].float()).sum(dim=-1).clamp(min=1.0)
                dom_ratio = n_dom / n_tot

                if collect_generic_bank and decomp["t_dom_mask"].any():
                    gen_embs_list.append(attn_out.token_embs[decomp["t_dom_mask"]].detach().cpu())

            t_eots.append(t_eot.cpu())
            t_as.append(t_a.cpu())
            t_rs.append(t_hat_r.cpu())
            rhos.append(rho.cpu())
            dom_ratios.append(dom_ratio.cpu())

        if collect_generic_bank and gen_embs_list:
            bank = torch.cat(gen_embs_list, dim=0)
            self.generic_token_bank = bank[:2048] if bank.size(0) > 2048 else bank

        return {
            "t_eot": torch.cat(t_eots, dim=0),
            "t_a": torch.cat(t_as, dim=0),
            "t_hat_r": torch.cat(t_rs, dim=0),
            "rho": torch.cat(rhos, dim=0),
            "dom_ratio": torch.cat(dom_ratios, dim=0),
        }

    def run_attention_dominance_diagnostic(
        self,
        sample_texts: List[str],
        prefix_mode: str = "passage",
    ) -> Dict[str, object]:
        attn_out = self.text_encoder.encode_with_attentions(sample_texts, prefix_mode=prefix_mode)
        decomp = self.decomposer.decompose(attn_out, tokenizer=self.text_encoder.tokenizer)
        alpha_orig = decomp["alpha"]

        _, masked_layer_attns = self.text_encoder.encode_with_masked_tokens(
            attn_out.input_ids,
            attn_out.attention_mask,
            decomp["t_dom_mask"],
            mode="mask_token",
        )
        gamma = attn_out.layer_global_norms.unsqueeze(-1)
        alpha_masked = (gamma * masked_layer_attns).sum(dim=1) / gamma.sum(dim=1).clamp(min=1e-8)

        generic_mass_list = []
        disc_gain_list = []
        example_profile = None

        B, S = alpha_orig.shape
        for b in range(B):
            valid = attn_out.attention_mask[b].bool()
            freq_b = decomp["freq_scores"][b]
            dom_b = decomp["t_dom_mask"][b]
            disc_b = decomp["t_disc_mask"][b]

            is_generic = valid & (freq_b > self.cfg.freq_threshold)
            generic_mass_list.append(float(alpha_orig[b, is_generic].sum().item()))

            if disc_b.any() and dom_b.any():
                before_disc = float(alpha_orig[b, disc_b].mean().item())
                after_disc = float(alpha_masked[b, disc_b].mean().item())
                if before_disc > 1e-7:
                    disc_gain_list.append((after_disc - before_disc) / before_disc)

                if example_profile is None and int(valid.sum().item()) >= 18:
                    toks = attn_out.tokens_list[b]
                    prof_toks, prof_orig, prof_mask, prof_is_dom = [], [], [], []
                    for i in range(S):
                        if not valid[i] or toks[i] in _SPECIAL_TOKENS:
                            continue
                        if i <= 2 and _normalize_subword(toks[i]) in {"query", "passage", ":"}:
                            continue
                        prof_toks.append(toks[i])
                        prof_orig.append(float(alpha_orig[b, i].item()))
                        prof_mask.append(float(alpha_masked[b, i].item()))
                        prof_is_dom.append(bool(dom_b[i].item()))
                        if len(prof_toks) >= 28:
                            break
                    example_profile = {
                        "tokens": prof_toks,
                        "orig_attention": prof_orig,
                        "masked_attention": prof_mask,
                        "is_dominant_generic": prof_is_dom,
                    }

        return {
            "num_samples": B,
            "mean_generic_attention_mass": float(np.mean(generic_mass_list)) if generic_mass_list else 0.0,
            "std_generic_attention_mass": float(np.std(generic_mass_list)) if generic_mass_list else 0.0,
            "mean_disc_attention_relative_gain": float(np.mean(disc_gain_list)) if disc_gain_list else 0.0,
            "std_disc_attention_relative_gain": float(np.std(disc_gain_list)) if disc_gain_list else 0.0,
            "example_profile": example_profile,
        }

    def score_zero_shot_classification(
        self,
        graph_embs: torch.Tensor,
        class_prompts: List[str],
        edge_index: Optional[torch.Tensor] = None,
        extra_aspect_prompts: Optional[List[List[str]]] = None,
        node_text_embs_for_homophily: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        t0 = time.perf_counter()
        v_cls = F.normalize(graph_embs.float(), p=2, dim=-1)
        cal = self.encode_calibrated_texts(class_prompts, prefix_mode="query", collect_generic_bank=True)
        t_eot = F.normalize(cal["t_eot"].float(), p=2, dim=-1)
        t_hat_r = F.normalize(cal["t_hat_r"].float(), p=2, dim=-1)

        if extra_aspect_prompts is not None:
            flat_aspects = []
            counts = []
            for aspect_list in extra_aspect_prompts:
                counts.append(len(aspect_list))
                flat_aspects.extend(aspect_list)
            if flat_aspects:
                asp_cal = self.encode_calibrated_texts(flat_aspects, prefix_mode="query")
                asp_r = F.normalize(asp_cal["t_hat_r"].float(), p=2, dim=-1)
                grouped_r = []
                offset = 0
                for cnt in counts:
                    if cnt > 0:
                        grouped_r.append(F.normalize(asp_r[offset : offset + cnt].mean(dim=0), p=2, dim=-1))
                    else:
                        grouped_r.append(t_hat_r[len(grouped_r)])
                    offset += cnt
                llm_proto = torch.stack(grouped_r, dim=0)
                t_hat_r = F.normalize(0.40 * t_hat_r + 0.60 * llm_proto, p=2, dim=-1)

        v_disc = v_cls
        if self.cfg.enable_subspace_debiasing:
            mu, basis = compute_generic_subspace(
                v_cls,
                generic_token_embs=self.generic_token_bank,
                rank=self.cfg.subspace_rank,
            )
            v_disc = apply_orthogonal_subspace_debiasing(
                v_cls, mu, basis, strength=self.cfg.subspace_strength, center_weight=0.50
            )
            t_hat_r = apply_orthogonal_subspace_debiasing(
                t_hat_r, mu, basis, strength=self.cfg.subspace_strength, center_weight=0.25
            )

        sim_global = v_cls @ t_eot.T
        sim_disc = v_disc @ t_hat_r.T

        if self.cfg.enable_two_stage_retrieval:
            C = sim_global.size(1)
            k_eff = min(self.cfg.top_k, C)
            if k_eff < C:
                _, topk_idx = torch.topk(sim_global, k=k_eff, dim=1)
                mask = torch.zeros_like(sim_global, dtype=torch.bool)
                mask.scatter_(1, topk_idx, True)
                fused = self.cfg.fusion_lambda * sim_global + (1.0 - self.cfg.fusion_lambda) * sim_disc
                scores = torch.where(mask, fused, sim_global - 1.0)
            else:
                scores = self.cfg.fusion_lambda * sim_global + (1.0 - self.cfg.fusion_lambda) * sim_disc
        else:
            scores = sim_disc

        if self.cfg.enable_prior_calibration:
            scores = prior_preserving_calibration(
                scores,
                temperature=self.cfg.temperature,
                zscore_weight=self.cfg.prior_zscore_weight,
                balance_iters=3,
                balance_weight=self.cfg.prior_balance_weight,
            )

        homophily_est = 0.0
        if self.cfg.enable_homophily_propagation and edge_index is not None:
            ref_x = node_text_embs_for_homophily if node_text_embs_for_homophily is not None else v_cls
            homophily_est = estimate_unsupervised_homophily(ref_x, edge_index)
            scores = homophily_adaptive_propagation(
                scores,
                edge_index=edge_index,
                homophily_score=homophily_est,
                num_steps=self.cfg.propagation_steps,
                temperature=self.cfg.temperature,
                max_alpha=self.cfg.propagation_max_alpha,
            )

        elapsed = time.perf_counter() - t0
        meta = {
            "inference_time_sec": round(elapsed, 4),
            "mean_rho": round(float(cal["rho"].mean().item()), 4),
            "mean_dom_ratio": round(float(cal["dom_ratio"].mean().item()), 4),
            "estimated_homophily": round(homophily_est, 4),
        }
        return scores, meta

    def two_stage_graph_retrieval_benchmark(
        self,
        graph_embs: torch.Tensor,
        query_texts: List[str],
        query_labels: np.ndarray,
        graph_labels: np.ndarray,
        top_k_values: List[int] = [5, 20, 50, 100, 200, 300, 500],
        coarse_graph_embs: Optional[torch.Tensor] = None,
    ) -> List[Dict[str, float]]:
        v_fine = F.normalize(graph_embs.float(), p=2, dim=-1)
        v_coarse = F.normalize(coarse_graph_embs.float(), p=2, dim=-1) if coarse_graph_embs is not None else v_fine
        N = v_fine.size(0)
        cal = self.encode_calibrated_texts(query_texts, prefix_mode="query")
        t_eot = F.normalize(cal["t_eot"].float(), p=2, dim=-1)
        t_hat_r = F.normalize(cal["t_hat_r"].float(), p=2, dim=-1)

        sim_global = t_eot @ v_coarse.T
        results = []
        for K in top_k_values:
            k_eff = min(K, N)
            t0 = time.perf_counter()
            top_vals, top_idx = torch.topk(sim_global, k=k_eff, dim=1)
            cand_v = v_fine[top_idx]
            sim_disc_k = torch.einsum("qd,qkd->qk", t_hat_r, cand_v)
            Q, _, D = cand_v.shape
            H = self.cfg.num_heads
            Dh = D // H
            qh = F.normalize(t_hat_r.view(Q, 1, H, Dh), p=2, dim=-1)
            kh = F.normalize(cand_v.view(Q, k_eff, H, Dh), p=2, dim=-1)
            mh_sim = (qh * kh).sum(dim=-1).mean(dim=-1)
            fine_sim = 0.5 * sim_disc_k + 0.5 * mh_sim

            fused = self.cfg.fusion_lambda * top_vals + (1.0 - self.cfg.fusion_lambda) * fine_sim
            r_k = min(5, k_eff)
            _, r_pos = torch.topk(fused, k=r_k, dim=1)
            r_graph_idx = torch.gather(top_idx, 1, r_pos).cpu().numpy()
            hits = []
            for qi in range(Q):
                cand_lbls = graph_labels[r_graph_idx[qi]]
                vals_u, cnts_u = np.unique(cand_lbls, return_counts=True)
                pred_c = vals_u[cnts_u.argmax()]
                hits.append(int(pred_c == query_labels[qi]))
            acc = float(np.mean(hits) * 100.0)
            elapsed = time.perf_counter() - t0
            results.append({"top_k": K, "accuracy": round(acc, 2), "inference_time_sec": round(elapsed, 4)})
        return results
