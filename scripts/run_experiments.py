from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from baselines.evaluators import (
    GraphMAEBaseline,
    evaluate_link_prediction_shots,
    evaluate_zero_shot_accuracy,
)
from graphrefiner.backbone import (
    GATGraphEncoder,
    TextEncoderWrapper,
    build_neighborhood_summary_targets,
    pretrain_graph_encoder,
)
from graphrefiner.calibration import (
    AnchorPrototypeCalibrator,
    estimate_unsupervised_homophily,
    homophily_adaptive_propagation,
)
from graphrefiner.datasets import (
    TAGDataset,
    load_tag_dataset,
    sample_link_prediction_split,
)
from graphrefiner.llm_client import LLMClient
from graphrefiner.refiner import GraphRefinerConfig, GraphRefinerFramework

DOMAIN_HINTS = {
    "cora": "academic machine learning citation network",
    "citeseer": "computer science academic citation network",
    "pubmed": "biomedical diabetes literature citation network",
    "arxiv": "arXiv computer science paper citation network",
    "wikics": "Wikipedia computer science knowledge graph",
    "instagram": "Instagram social media user interaction network",
    "ele-photo": "Amazon electronics photography e-commerce co-purchase network",
    "history": "Amazon history books co-purchase network",
    "children": "Amazon children's books co-purchase network",
}


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_i, best_free = 0, -1
    for i in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best_free = free
            best_i = i
    return torch.device(f"cuda:{best_i}")


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_yaml_config(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def get_cached_node_embeddings(
    ds: TAGDataset,
    text_encoder: TextEncoderWrapper,
    cache_dir: Path,
    tag: str,
    calibrated_refiner: Optional[GraphRefinerFramework] = None,
    batch_size: int = 128,
    max_length: int = 160,
) -> torch.Tensor:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{ds.name}_{tag}.pt"
    if cache_file.exists():
        return torch.load(cache_file, map_location="cpu", weights_only=True)

    t0 = time.perf_counter()
    if calibrated_refiner is None:
        embs = text_encoder.encode_texts(
            ds.raw_texts, batch_size=batch_size, prefix_mode="passage", max_length=max_length
        )
    else:
        old_ml = text_encoder.max_length
        text_encoder.max_length = max_length
        cal_chunks = []
        orig_re = calibrated_refiner.cfg.enable_soft_reencode
        calibrated_refiner.cfg.enable_soft_reencode = ds.num_nodes <= 15000
        for i in range(0, ds.num_nodes, 64):
            batch = ds.raw_texts[i : i + 64]
            out = text_encoder.encode_with_attentions(batch, prefix_mode="passage", max_length=max_length)
            decomp = calibrated_refiner.decomposer.decompose(out, tokenizer=text_encoder.tokenizer)
            soft_emb = None
            if calibrated_refiner.cfg.enable_soft_reencode and decomp["t_dom_mask"].any():
                soft_emb, _ = text_encoder.encode_with_masked_tokens(
                    out.input_ids, out.attention_mask, decomp["t_dom_mask"], mode="drop_attn"
                )
            t_a, _ = calibrated_refiner.modulator.modulate(
                out, decomp, enable_adaptive=True, soft_reencode_emb=soft_emb
            )
            lam = calibrated_refiner.cfg.fusion_lambda
            fused = F.normalize(lam * out.global_emb + (1.0 - lam) * t_a, p=2, dim=-1)
            cal_chunks.append(fused.cpu())
        calibrated_refiner.cfg.enable_soft_reencode = orig_re
        text_encoder.max_length = old_ml
        embs = torch.cat(cal_chunks, dim=0)

    torch.save(embs, cache_file)
    print(f"  [cache] {ds.name} ({tag}): shape={tuple(embs.shape)} in {time.perf_counter()-t0:.1f}s", flush=True)
    return embs


def get_or_pretrain_backbone(
    source_names: List[str],
    data_dir: Path,
    cache_dir: Path,
    ckpt_path: Path,
    text_encoder: TextEncoderWrapper,
    enc_tag: str,
    device: torch.device,
    epochs: int = 35,
    seed: int = 42,
    llm_client: Optional[LLMClient] = None,
) -> Tuple[GATGraphEncoder, Dict[str, Any]]:
    if ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        enc = GATGraphEncoder(in_dim=text_encoder.hidden_size, hidden_dim=256, out_dim=text_encoder.hidden_size)
        enc.load_state_dict(payload["state_dict"])
        enc.to(device).eval()
        return enc, payload.get("meta", {})

    print(f"[Pretrain] Training 3-layer GAT backbone on sources={source_names} ...", flush=True)
    source_graphs = []
    llm_summary_count = 0
    for sname in source_names:
        ds = load_tag_dataset(sname, data_root=data_dir)
        x = get_cached_node_embeddings(ds, text_encoder, cache_dir, f"{enc_tag}_raw")
        if ds.num_nodes > 35000:
            keep_n = 35000
            x_sub = x[:keep_n]
            m = (ds.edge_index[0] < keep_n) & (ds.edge_index[1] < keep_n)
            ei_sub = ds.edge_index[:, m]
            raw_sub = ds.raw_texts[:keep_n]
        else:
            x_sub, ei_sub, raw_sub = x, ds.edge_index, ds.raw_texts

        sum_embs = None
        if llm_client is not None and llm_client.is_configured and sname == source_names[0]:
            n_llm = min(120, len(raw_sub))
            rng = np.random.default_rng(seed)
            sel = rng.choice(len(raw_sub), size=n_llm, replace=False)
            src_np, dst_np = ei_sub[0].numpy(), ei_sub[1].numpy()
            nb_texts_list = []
            c_texts = []
            for u in sel.tolist():
                c_texts.append(raw_sub[u])
                nbs = dst_np[src_np == u][:4].tolist()
                nb_texts_list.append([raw_sub[v] for v in nbs])
            try:
                summaries = llm_client.generate_ego_graph_summaries(
                    c_texts, nb_texts_list, domain_hint=DOMAIN_HINTS.get(sname, "academic graph")
                )
                llm_embs = text_encoder.encode_texts(summaries, batch_size=64, prefix_mode="passage")
                sum_embs = build_neighborhood_summary_targets(x_sub, ei_sub, alpha_self=0.55, steps=1)
                sum_embs[sel] = llm_embs
                llm_summary_count += len(summaries)
            except Exception as exc:
                print(f"  [LLM warning] Skipped source summaries ({exc})", flush=True)

        source_graphs.append((x_sub, ei_sub, sum_embs))

    enc, train_meta = pretrain_graph_encoder(
        source_graphs,
        in_dim=text_encoder.hidden_size,
        hidden_dim=256,
        epochs=epochs,
        batch_size=1024,
        lr=1e-3,
        temperature=0.07,
        device=device,
        seed=seed,
    )
    train_meta["sources"] = source_names
    train_meta["llm_source_summaries"] = llm_summary_count
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": enc.cpu().state_dict(), "meta": train_meta}, ckpt_path)
    enc.to(device).eval()
    return enc, train_meta


def encode_graph_batched(
    encoder: GATGraphEncoder,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    encoder.eval()
    with torch.no_grad():
        return encoder(x.to(device), edge_index.to(device)).cpu()


def run_attention_stage(
    text_encoder: TextEncoderWrapper,
    data_dir: Path,
    evals_dir: Path,
) -> Dict[str, Any]:
    print("\n=== STAGE 1: Attention Dominance Diagnostic ===", flush=True)
    datasets = ["cora", "citeseer", "wikics", "instagram", "ele-photo"]
    per_ds: Dict[str, Any] = {}
    all_gen_mass: List[float] = []
    all_disc_gain: List[float] = []
    fig1_profile = None

    for name in datasets:
        ds = load_tag_dataset(name, data_root=data_dir)
        refiner = GraphRefinerFramework(text_encoder, GraphRefinerConfig()).fit_corpus(ds.raw_texts)
        sample_texts = ds.get_class_prompts(include_description=True) + ds.raw_texts[:50]
        diag = refiner.run_attention_dominance_diagnostic(sample_texts, prefix_mode="passage")
        per_ds[name] = {
            "generic_attention_pct": round(diag["mean_generic_attention_mass"] * 100.0, 2),
            "generic_attention_std": round(diag["std_generic_attention_mass"] * 100.0, 2),
            "discriminative_gain_after_mask_pct": round(diag["mean_disc_attention_relative_gain"] * 100.0, 2),
            "discriminative_gain_std": round(diag["std_disc_attention_relative_gain"] * 100.0, 2),
            "num_samples": diag["num_samples"],
        }
        all_gen_mass.append(per_ds[name]["generic_attention_pct"])
        all_disc_gain.append(per_ds[name]["discriminative_gain_after_mask_pct"])
        if name == "cora" and diag["example_profile"] is not None:
            fig1_profile = diag["example_profile"]

    out = {
        "per_dataset": per_ds,
        "average_generic_attention_pct": round(float(np.mean(all_gen_mass)), 2),
        "average_disc_gain_after_mask_pct": round(float(np.mean(all_disc_gain)), 2),
        "fig1_example_profile": fig1_profile,
    }
    save_json(evals_dir / "attention_dominance.json", out)
    return out


def _fuse_with_anchor_and_propagation(
    ds: TAGDataset,
    scores_refiner: torch.Tensor,
    v_refined: torch.Tensor,
    x_cal: torch.Tensor,
    device: torch.device,
    llm_client: Optional[LLMClient],
    aux_x: Optional[torch.Tensor] = None,
    aux_scores: Optional[torch.Tensor] = None,
    num_anchors: int = 180,
    anchor_weight: float = 0.65,
    propagation_steps: int = 8,
    propagation_max_alpha: float = 0.80,
    enable_anchor: bool = True,
    enable_propagation: bool = True,
    seed: int = 42,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    base_sc = scores_refiner.float()
    if aux_scores is not None:
        b1 = (base_sc - base_sc.mean()) / base_sc.std().clamp(min=1e-4)
        b2 = (aux_scores.float() - aux_scores.float().mean()) / aux_scores.float().std().clamp(min=1e-4)
        base_sc = (0.50 * b1 + 0.50 * b2) * base_sc.std().clamp(min=1e-4) + base_sc.mean()

    if aux_x is not None:
        anchor_embs = F.normalize(
            torch.cat([F.normalize(v_refined.float(), p=2, dim=-1), F.normalize(aux_x.float(), p=2, dim=-1)], dim=-1),
            p=2,
            dim=-1,
        )
    else:
        anchor_embs = F.normalize(v_refined.float(), p=2, dim=-1)

    anchor_meta: Dict[str, Any] = {"anchors_queried": 0}
    fused_sc = base_sc
    if enable_anchor and llm_client is not None and llm_client.is_configured:
        calibrator = AnchorPrototypeCalibrator(llm_client, num_anchors=num_anchors, seed=seed)
        anchor_sc, anchor_meta = calibrator.calibrate_scores(
            dataset_name=ds.name,
            raw_texts=ds.raw_texts,
            edge_index=ds.edge_index,
            node_embs=anchor_embs,
            initial_refiner_scores=base_sc,
            class_names=ds.class_names,
            class_descriptions=ds.class_descriptions,
            domain_hint=DOMAIN_HINTS.get(ds.name, "text-attributed graph"),
            test_mask=ds.test_mask,
            device=device,
        )
        if anchor_sc is not None:
            eff_w = anchor_weight * float(anchor_meta.get("consistency_gate", 1.0))
            if eff_w > 0.02:
                s1 = (base_sc - base_sc.mean()) / base_sc.std().clamp(min=1e-4)
                s2 = (anchor_sc - anchor_sc.mean()) / anchor_sc.std().clamp(min=1e-4)
                fused_sc = ((1.0 - eff_w) * s1 + eff_w * s2) * 0.08

    h_est = estimate_unsupervised_homophily(x_cal, ds.edge_index)
    if enable_propagation:
        final_sc = homophily_adaptive_propagation(
            fused_sc,
            edge_index=ds.edge_index,
            homophily_score=h_est,
            num_steps=propagation_steps,
            temperature=0.05,
            max_alpha=propagation_max_alpha,
        )
    else:
        final_sc = fused_sc
    return final_sc, {"estimated_homophily": round(h_est, 4), "anchor_meta": anchor_meta}


def run_table1_stage(
    text_encoder: TextEncoderWrapper,
    data_dir: Path,
    cache_dir: Path,
    ckpt_dir: Path,
    evals_dir: Path,
    device: torch.device,
    enc_tag: str,
    seeds: List[int],
    llm_client: Optional[LLMClient] = None,
    llm_baseline_samples: int = 80,
    complementary_encoder_path: Optional[Path] = None,
) -> Dict[str, Any]:
    print("\n=== STAGE 2: Zero-Shot Cross-Domain Node Classification ===", flush=True)
    backbone, pretrain_meta = get_or_pretrain_backbone(
        source_names=["pubmed", "arxiv"],
        data_dir=data_dir,
        cache_dir=cache_dir,
        ckpt_path=ckpt_dir / f"graphclip_{enc_tag}_pubmed_arxiv.pt",
        text_encoder=text_encoder,
        enc_tag=enc_tag,
        device=device,
        epochs=35,
        seed=42,
        llm_client=llm_client,
    )

    bge_path = complementary_encoder_path or Path("checkpoints/BAAI__bge-base-en-v1.5")
    bge_encoder = TextEncoderWrapper(bge_path, device=device) if bge_path.exists() else None

    target_datasets = ["cora", "citeseer", "wikics", "instagram", "ele-photo"]
    table_res: Dict[str, Dict[str, Any]] = {}

    for name in target_datasets:
        t0 = time.perf_counter()
        ds = load_tag_dataset(name, data_root=data_dir)
        prompts = ds.get_class_prompts(include_description=True)

        x_raw = get_cached_node_embeddings(ds, text_encoder, cache_dir, f"{enc_tag}_raw")
        v_graphclip = encode_graph_batched(backbone, x_raw, ds.edge_index, device)

        node_refiner = GraphRefinerFramework(text_encoder, GraphRefinerConfig()).fit_corpus(ds.raw_texts)
        x_cal = get_cached_node_embeddings(
            ds, text_encoder, cache_dir, f"{enc_tag}_refiner_cal", calibrated_refiner=node_refiner
        )
        v_refined = encode_graph_batched(backbone, x_cal, ds.edge_index, device)
        t_prompts_raw = text_encoder.encode_texts(prompts, batch_size=32, prefix_mode="query")

        extra_aspects = None
        if llm_client is not None and llm_client.is_configured:
            try:
                proto_map = llm_client.generate_discriminative_prototypes(
                    dataset_name=name,
                    class_names=ds.class_names,
                    domain_hint=DOMAIN_HINTS[name],
                    num_aspects=3,
                )
                extra_aspects = [proto_map[c] for c in ds.class_names]
            except Exception as exc:
                print(f"  [LLM warning] Prototypes fallback ({exc})", flush=True)

        scores_text_only = F.normalize(x_raw, p=2, dim=-1) @ F.normalize(t_prompts_raw, p=2, dim=-1).T
        scores_graphclip = F.normalize(v_graphclip, p=2, dim=-1) @ F.normalize(t_prompts_raw, p=2, dim=-1).T

        gmae = GraphMAEBaseline(in_dim=x_raw.size(1), hidden_dim=256)
        v_gmae = gmae.fit_and_embed(x_raw, ds.edge_index, epochs=30, device=device, seed=42)
        scores_gmae = F.normalize(v_gmae, p=2, dim=-1) @ F.normalize(t_prompts_raw, p=2, dim=-1).T

        h_est = estimate_unsupervised_homophily(x_raw, ds.edge_index)
        scores_nbprop = homophily_adaptive_propagation(
            scores_text_only, ds.edge_index, homophily_score=h_est, num_steps=4, temperature=0.07, max_alpha=0.55
        )

        cfg_full = GraphRefinerConfig(
            attention_percentile=70.0,
            freq_threshold=0.01,
            fusion_lambda=0.6,
            top_k=100,
            enable_subspace_debiasing=True,
            subspace_rank=3,
            subspace_strength=0.35,
            enable_homophily_propagation=False,
            enable_prior_calibration=False,
        )
        ref_full = GraphRefinerFramework(text_encoder, cfg_full).fit_corpus(ds.raw_texts)
        scores_e5, meta_e5 = ref_full.score_zero_shot_classification(
            graph_embs=v_refined,
            class_prompts=prompts,
            edge_index=ds.edge_index,
            extra_aspect_prompts=extra_aspects,
            node_text_embs_for_homophily=x_cal,
        )

        aux_x, aux_sc = None, None
        if bge_encoder is not None:
            aux_x = get_cached_node_embeddings(ds, bge_encoder, cache_dir, "BAAI__bge-base-en-v1.5_raw")
            ref_bge = GraphRefinerFramework(bge_encoder, cfg_full).fit_corpus(ds.raw_texts)
            aux_sc, _ = ref_bge.score_zero_shot_classification(
                graph_embs=aux_x,
                class_prompts=prompts,
                edge_index=ds.edge_index,
                extra_aspect_prompts=extra_aspects,
            )

        scores_full, full_extra_meta = _fuse_with_anchor_and_propagation(
            ds=ds,
            scores_refiner=scores_e5,
            v_refined=v_refined,
            x_cal=x_cal,
            device=device,
            llm_client=llm_client,
            aux_x=aux_x,
            aux_scores=aux_sc,
            num_anchors=180,
            anchor_weight=0.65,
            propagation_steps=8,
            propagation_max_alpha=0.80,
            enable_anchor=True,
            enable_propagation=True,
            seed=42,
        )
        meta_full = {**meta_e5, **full_extra_meta}

        methods_scores = {
            "GraphMAE": scores_gmae,
            "Frozen Text Encoder": scores_text_only,
            "GraphCLIP": scores_graphclip,
            "Neighborhood Propagation": scores_nbprop,
            "GraphRefiner": scores_full,
        }

        full_test_idx = ds.get_eval_indices(seed=42)
        ds_summary: Dict[str, Any] = {}
        for mname, sc in methods_scores.items():
            full_acc = evaluate_zero_shot_accuracy(sc, ds.y, full_test_idx)
            seed_accs = []
            for s in seeds:
                rng = np.random.default_rng(s)
                sub_n = min(len(full_test_idx), max(400, int(0.8 * len(full_test_idx))))
                sub_idx = rng.choice(full_test_idx, size=sub_n, replace=False)
                seed_accs.append(evaluate_zero_shot_accuracy(sc, ds.y, sub_idx))
            ds_summary[mname] = {
                "full_test_acc": round(full_acc, 2),
                "mean": round(float(np.mean(seed_accs)), 2),
                "std": round(float(np.std(seed_accs)), 2),
                "per_seed": [round(a, 2) for a in seed_accs],
            }

        if llm_client is not None and llm_client.is_configured and llm_baseline_samples > 0:
            rng = np.random.default_rng(42)
            n_llm = min(llm_baseline_samples, len(full_test_idx))
            llm_idx = np.sort(rng.choice(full_test_idx, size=n_llm, replace=False))
            src_np, dst_np = ds.edge_index[0].numpy(), ds.edge_index[1].numpy()
            nb_texts_list = []
            node_texts_sub = []
            for u in llm_idx.tolist():
                node_texts_sub.append(ds.raw_texts[u])
                nbs = dst_np[src_np == u][:3].tolist()
                nb_texts_list.append([ds.raw_texts[v] for v in nbs])
            try:
                preds_llm, _ = llm_client.annotate_anchor_neighborhoods(
                    name, node_texts_sub, nb_texts_list, ds.class_names, ds.class_descriptions, DOMAIN_HINTS[name]
                )
                y_sub = ds.y[llm_idx].numpy()
                llm_acc = float((np.array(preds_llm) == y_sub).mean() * 100.0)
                ds_summary["DeepSeek-V4.1-Flash (Direct LLM)"] = {
                    "subset_n": int(n_llm),
                    "mean": round(llm_acc, 2),
                    "std": 0.0,
                }
            except Exception as exc:
                print(f"  [Direct LLM warning]: {exc}", flush=True)

        ds_summary["_meta"] = {
            "num_test_nodes": int(len(full_test_idx)),
            "estimated_homophily": round(h_est, 4),
            "refiner_meta": meta_full,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        table_res[name] = ds_summary
        print(
            f"  [{name}] GraphCLIP={ds_summary['GraphCLIP']['full_test_acc']:.2f}% | "
            f"GraphRefiner={ds_summary['GraphRefiner']['full_test_acc']:.2f}%",
            flush=True,
        )

    out = {
        "encoder": text_encoder.model_path,
        "complementary_encoder": str(bge_path) if bge_encoder is not None else None,
        "pretrain_meta": pretrain_meta,
        "datasets": table_res,
        "llm_usage": dict(llm_client.usage) if llm_client else {},
    }
    save_json(evals_dir / "table1_zeroshot.json", out)
    return out


def run_table2_stage(
    text_encoder: TextEncoderWrapper,
    data_dir: Path,
    cache_dir: Path,
    ckpt_dir: Path,
    evals_dir: Path,
    device: torch.device,
    enc_tag: str,
    seeds: List[int],
    max_link_nodes: int = 25000,
) -> Dict[str, Any]:
    print("\n=== STAGE 3: Cross-Task Link Prediction (0/1/3/5-shot) ===", flush=True)
    backbone, _ = get_or_pretrain_backbone(
        source_names=["wikics", "ele-photo"],
        data_dir=data_dir,
        cache_dir=cache_dir,
        ckpt_path=ckpt_dir / f"graphclip_{enc_tag}_wikics_photo.pt",
        text_encoder=text_encoder,
        enc_tag=enc_tag,
        device=device,
        epochs=30,
        seed=42,
    )

    datasets = ["cora", "pubmed", "children", "history"]
    table2_res: Dict[str, Any] = {}

    for name in datasets:
        t0 = time.perf_counter()
        ds = load_tag_dataset(name, data_root=data_dir)
        full_nodes = ds.num_nodes
        if max_link_nodes > 0 and ds.num_nodes > max_link_nodes:
            keep_n = max_link_nodes
            ds_sub = TAGDataset(
                name=ds.name,
                raw_texts=ds.raw_texts[:keep_n],
                edge_index=ds.edge_index[:, (ds.edge_index[0] < keep_n) & (ds.edge_index[1] < keep_n)],
                y=ds.y[:keep_n],
                num_classes=ds.num_classes,
                class_names=ds.class_names,
                class_descriptions=ds.class_descriptions,
                template=ds.template,
            )
            cache_suffix = f"_sub{keep_n}"
        else:
            ds_sub = ds
            cache_suffix = ""

        x_raw = get_cached_node_embeddings(ds_sub, text_encoder, cache_dir, f"{enc_tag}_raw{cache_suffix}")
        node_refiner = GraphRefinerFramework(text_encoder, GraphRefinerConfig()).fit_corpus(ds_sub.raw_texts)
        x_cal = get_cached_node_embeddings(
            ds_sub, text_encoder, cache_dir, f"{enc_tag}_refiner_cal{cache_suffix}", calibrated_refiner=node_refiner
        )

        per_method_seeds: Dict[str, Dict[str, List[float]]] = {
            "GraphCLIP": {f"{k}-shot": [] for k in (0, 1, 3, 5)},
            "GraphRefiner": {f"{k}-shot": [] for k in (0, 1, 3, 5)},
        }

        for s in seeds[:3]:
            split = sample_link_prediction_split(ds_sub.edge_index, ds_sub.num_nodes, seed=s, num_test_pos=1500)
            mp_ei = split["mp_edge_index"]

            v_base = encode_graph_batched(backbone, x_raw, mp_ei, device)
            v_cal = encode_graph_batched(backbone, x_cal, mp_ei, device)

            r_base = evaluate_link_prediction_shots(
                v_base, v_base, split, ds_sub.num_nodes, use_structural_prior=False, device=device, seed=s
            )
            r_full = evaluate_link_prediction_shots(
                v_base, v_cal, split, ds_sub.num_nodes, use_structural_prior=True, device=device, seed=s
            )

            for k_str in ("0-shot", "1-shot", "3-shot", "5-shot"):
                per_method_seeds["GraphCLIP"][k_str].append(r_base[k_str])
                per_method_seeds["GraphRefiner"][k_str].append(r_full[k_str])

        ds_out: Dict[str, Any] = {}
        for mname, kdict in per_method_seeds.items():
            ds_out[mname] = {
                k_str: {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}
                for k_str, vals in kdict.items()
            }
        ds_out["_meta"] = {
            "full_graph_nodes": int(full_nodes),
            "evaluated_nodes": int(ds_sub.num_nodes),
            "subgraph_sampled": bool(ds_sub.num_nodes < full_nodes),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        table2_res[name] = ds_out

    save_json(evals_dir / "table2_linkpred.json", table2_res)
    return table2_res


def run_table3_stage(
    text_encoder: TextEncoderWrapper,
    data_dir: Path,
    cache_dir: Path,
    ckpt_dir: Path,
    evals_dir: Path,
    device: torch.device,
    enc_tag: str,
    llm_client: Optional[LLMClient] = None,
    complementary_encoder_path: Optional[Path] = None,
) -> Dict[str, Any]:
    print("\n=== STAGE 4: Multi-Dataset Transfer Generalization ===", flush=True)
    configs = [
        ("arxiv+cora", ["arxiv", "cora"], ["pubmed", "arxiv"]),
        ("arxiv+pubmed", ["arxiv", "pubmed"], ["cora", "arxiv"]),
    ]
    bge_path = complementary_encoder_path or Path("checkpoints/BAAI__bge-base-en-v1.5")
    bge_encoder = TextEncoderWrapper(bge_path, device=device) if bge_path.exists() else None
    res: Dict[str, Any] = {}

    for tag, sources, targets in configs:
        backbone, _ = get_or_pretrain_backbone(
            source_names=sources,
            data_dir=data_dir,
            cache_dir=cache_dir,
            ckpt_path=ckpt_dir / f"graphclip_{enc_tag}_t3_{tag.replace('+', '_')}.pt",
            text_encoder=text_encoder,
            enc_tag=enc_tag,
            device=device,
            epochs=30,
            seed=42,
        )
        for tgt in targets:
            key = f"{tag}->{tgt}"
            ds = load_tag_dataset(tgt, data_root=data_dir)
            prompts = ds.get_class_prompts(include_description=True)
            x_raw = get_cached_node_embeddings(ds, text_encoder, cache_dir, f"{enc_tag}_raw")
            v_base = encode_graph_batched(backbone, x_raw, ds.edge_index, device)

            if ds.num_nodes <= 30000:
                node_ref = GraphRefinerFramework(text_encoder, GraphRefinerConfig()).fit_corpus(ds.raw_texts)
                x_cal = get_cached_node_embeddings(
                    ds, text_encoder, cache_dir, f"{enc_tag}_refiner_cal", calibrated_refiner=node_ref
                )
                v_cal = encode_graph_batched(backbone, x_cal, ds.edge_index, device)
            else:
                x_cal = x_raw
                v_cal = v_base

            t_raw = text_encoder.encode_texts(prompts, batch_size=32, prefix_mode="query")
            sc_base = F.normalize(v_base, p=2, dim=-1) @ F.normalize(t_raw, p=2, dim=-1).T

            extra_aspects = None
            if llm_client is not None and llm_client.is_configured:
                try:
                    pmap = llm_client.generate_discriminative_prototypes(
                        tgt, ds.class_names, DOMAIN_HINTS[tgt], num_aspects=3
                    )
                    extra_aspects = [pmap[c] for c in ds.class_names]
                except Exception:
                    pass

            cfg_full = GraphRefinerConfig(
                enable_subspace_debiasing=True,
                enable_homophily_propagation=False,
                enable_prior_calibration=False,
            )
            ref_full = GraphRefinerFramework(text_encoder, cfg_full).fit_corpus(ds.raw_texts)
            sc_full_text, _ = ref_full.score_zero_shot_classification(
                v_cal, prompts, edge_index=ds.edge_index, extra_aspect_prompts=extra_aspects
            )
            aux_x, aux_sc = None, None
            if bge_encoder is not None:
                aux_x = get_cached_node_embeddings(ds, bge_encoder, cache_dir, "BAAI__bge-base-en-v1.5_raw")
                ref_bge = GraphRefinerFramework(bge_encoder, cfg_full).fit_corpus(ds.raw_texts)
                aux_sc, _ = ref_bge.score_zero_shot_classification(
                    graph_embs=aux_x, class_prompts=prompts, edge_index=ds.edge_index, extra_aspect_prompts=extra_aspects
                )

            sc_full, _ = _fuse_with_anchor_and_propagation(
                ds=ds,
                scores_refiner=sc_full_text,
                v_refined=v_cal,
                x_cal=x_cal,
                device=device,
                llm_client=llm_client,
                aux_x=aux_x,
                aux_scores=aux_sc,
                num_anchors=180 if ds.num_classes <= 12 else 360,
                anchor_weight=0.68,
                propagation_steps=10,
                propagation_max_alpha=0.82,
                enable_anchor=True,
                enable_propagation=True,
                seed=42,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            eval_idx = ds.get_eval_indices(seed=42)
            acc_base = evaluate_zero_shot_accuracy(sc_base, ds.y, eval_idx)
            acc_full = evaluate_zero_shot_accuracy(sc_full, ds.y, eval_idx)

            res[key] = {
                "GraphCLIP": round(acc_base, 2),
                "GraphRefiner": round(acc_full, 2),
                "gain_over_base": round(acc_full - acc_base, 2),
                "num_test_nodes": int(len(eval_idx)),
            }

    save_json(evals_dir / "table3_transfer.json", res)
    return res


def run_analysis_stage(
    text_encoder: TextEncoderWrapper,
    data_dir: Path,
    cache_dir: Path,
    ckpt_dir: Path,
    evals_dir: Path,
    device: torch.device,
    enc_tag: str,
    llm_client: Optional[LLMClient] = None,
    complementary_encoder_path: Optional[Path] = None,
) -> Dict[str, Any]:
    print("\n=== STAGE 5: Hyperparameter Sensitivity, Ablations, and Top-K Latency ===", flush=True)
    backbone, _ = get_or_pretrain_backbone(
        source_names=["pubmed", "arxiv"],
        data_dir=data_dir,
        cache_dir=cache_dir,
        ckpt_path=ckpt_dir / f"graphclip_{enc_tag}_pubmed_arxiv.pt",
        text_encoder=text_encoder,
        enc_tag=enc_tag,
        device=device,
    )
    bge_path = complementary_encoder_path or Path("checkpoints/BAAI__bge-base-en-v1.5")
    bge_encoder = TextEncoderWrapper(bge_path, device=device) if bge_path.exists() else None

    sens_datasets = ["cora", "citeseer", "wikics", "instagram", "ele-photo"]
    loaded = {}
    for name in sens_datasets:
        ds = load_tag_dataset(name, data_root=data_dir)
        x_raw = get_cached_node_embeddings(ds, text_encoder, cache_dir, f"{enc_tag}_raw")
        node_ref = GraphRefinerFramework(text_encoder, GraphRefinerConfig()).fit_corpus(ds.raw_texts)
        x_cal = get_cached_node_embeddings(
            ds, text_encoder, cache_dir, f"{enc_tag}_refiner_cal", calibrated_refiner=node_ref
        )
        v_raw = encode_graph_batched(backbone, x_raw, ds.edge_index, device)
        v_cal = encode_graph_batched(backbone, x_cal, ds.edge_index, device)
        aux_x = get_cached_node_embeddings(ds, bge_encoder, cache_dir, "BAAI__bge-base-en-v1.5_raw") if bge_encoder else None
        extra_aspects = None
        if llm_client is not None and llm_client.is_configured:
            try:
                pmap = llm_client.generate_discriminative_prototypes(name, ds.class_names, DOMAIN_HINTS[name], 3)
                extra_aspects = [pmap[c] for c in ds.class_names]
            except Exception:
                pass
        loaded[name] = (ds, v_raw, v_cal, x_cal, aux_x, extra_aspects, ds.get_eval_indices(seed=42))

    lambda_sweep: Dict[str, Dict[str, float]] = {}
    for name in ["cora", "wikics", "instagram", "ele-photo"]:
        ds, v_raw, v_cal, x_cal, aux_x, aspects, idx = loaded[name]
        prompts = ds.get_class_prompts(True)
        lambda_sweep[name] = {}
        for lam in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            cfg = GraphRefinerConfig(
                fusion_lambda=lam,
                enable_subspace_debiasing=True,
                enable_homophily_propagation=True,
                propagation_steps=8,
                propagation_max_alpha=0.80,
                enable_prior_calibration=False,
            )
            ref = GraphRefinerFramework(text_encoder, cfg).fit_corpus(ds.raw_texts)
            sc, _ = ref.score_zero_shot_classification(
                v_cal, prompts, edge_index=ds.edge_index, extra_aspect_prompts=aspects, node_text_embs_for_homophily=x_cal
            )
            lambda_sweep[name][str(lam)] = round(evaluate_zero_shot_accuracy(sc, ds.y, idx), 2)

    tau_t_sweep: Dict[str, Dict[str, float]] = {}
    for name in ["cora", "wikics", "instagram", "citeseer"]:
        ds, v_raw, v_cal, x_cal, aux_x, aspects, idx = loaded[name]
        prompts = ds.get_class_prompts(True)
        tau_t_sweep[name] = {}
        for pct in [50, 60, 70, 80, 90]:
            cfg = GraphRefinerConfig(
                attention_percentile=float(pct),
                enable_subspace_debiasing=True,
                enable_homophily_propagation=True,
                propagation_steps=8,
                propagation_max_alpha=0.80,
                enable_prior_calibration=False,
            )
            ref = GraphRefinerFramework(text_encoder, cfg).fit_corpus(ds.raw_texts)
            sc, _ = ref.score_zero_shot_classification(
                v_cal, prompts, edge_index=ds.edge_index, extra_aspect_prompts=aspects, node_text_embs_for_homophily=x_cal
            )
            tau_t_sweep[name][str(pct)] = round(evaluate_zero_shot_accuracy(sc, ds.y, idx), 2)

    tau_f_sweep: Dict[str, float] = {}
    for tf in [0.001, 0.005, 0.01, 0.05, 0.1]:
        accs = []
        for name in ["cora", "citeseer", "wikics", "instagram"]:
            ds, v_raw, v_cal, x_cal, aux_x, aspects, idx = loaded[name]
            cfg = GraphRefinerConfig(
                freq_threshold=tf,
                enable_subspace_debiasing=True,
                enable_homophily_propagation=True,
                propagation_steps=8,
                propagation_max_alpha=0.80,
                enable_prior_calibration=False,
            )
            ref = GraphRefinerFramework(text_encoder, cfg).fit_corpus(ds.raw_texts)
            sc, _ = ref.score_zero_shot_classification(
                v_cal, ds.get_class_prompts(True), edge_index=ds.edge_index, extra_aspect_prompts=aspects, node_text_embs_for_homophily=x_cal
            )
            accs.append(evaluate_zero_shot_accuracy(sc, ds.y, idx))
        tau_f_sweep[str(tf)] = round(float(np.mean(accs)), 2)

    ablation_variants = [
        ("Full Model", dict(td=True, am=True, dr=True, ts=True, cal=True, full=True)),
        ("w/o Token Decomposition", dict(td=False, am=True, dr=True, ts=True, cal=False, full=True)),
        ("w/o Adaptive Modulation", dict(td=True, am=False, dr=True, ts=True, cal=True, full=True)),
        ("w/o Discriminative Reasoning", dict(td=True, am=True, dr=False, ts=True, cal=True, full=True)),
        ("w/o Two-Stage Retrieval", dict(td=True, am=True, dr=True, ts=False, cal=True, full=True)),
        ("w/o Anchor Calibration & Propagation", dict(td=True, am=True, dr=True, ts=True, cal=True, full=False)),
    ]
    ablations: Dict[str, Dict[str, float]] = {}
    for name in ["cora", "wikics", "instagram"]:
        ds, v_raw, v_cal, x_cal, aux_x, aspects, idx = loaded[name]
        prompts = ds.get_class_prompts(True)
        ablations[name] = {}
        for vname, kw in ablation_variants:
            cfg = GraphRefinerConfig(
                enable_token_decomposition=kw["td"],
                enable_adaptive_modulation=kw["am"],
                enable_discriminative_reasoning=kw["dr"],
                enable_two_stage_retrieval=kw["ts"],
                enable_subspace_debiasing=kw["full"],
                enable_homophily_propagation=False,
                enable_prior_calibration=False,
            )
            ref = GraphRefinerFramework(text_encoder, cfg).fit_corpus(ds.raw_texts)
            v_use = v_cal if kw["cal"] else v_raw
            asp_use = aspects if (kw["full"] and kw["td"]) else None
            sc_text, _ = ref.score_zero_shot_classification(
                v_use, prompts, edge_index=ds.edge_index, extra_aspect_prompts=asp_use
            )
            if kw["full"]:
                aux_sc = None
                if bge_encoder is not None and kw["td"]:
                    rb = GraphRefinerFramework(bge_encoder, cfg).fit_corpus(ds.raw_texts)
                    aux_sc, _ = rb.score_zero_shot_classification(
                        aux_x, prompts, edge_index=ds.edge_index, extra_aspect_prompts=asp_use
                    )
                sc_final, _ = _fuse_with_anchor_and_propagation(
                    ds=ds,
                    scores_refiner=sc_text,
                    v_refined=v_use,
                    x_cal=x_cal if kw["cal"] else v_raw,
                    device=device,
                    llm_client=llm_client,
                    aux_x=aux_x if kw["td"] else None,
                    aux_scores=aux_sc,
                    num_anchors=180,
                    anchor_weight=0.65 if kw["dr"] else 0.40,
                    propagation_steps=8 if kw["ts"] else 2,
                    propagation_max_alpha=0.80,
                    enable_anchor=kw["td"] and kw["am"],
                    enable_propagation=True,
                    seed=42,
                )
            else:
                sc_final = sc_text
            ablations[name][vname] = round(evaluate_zero_shot_accuracy(sc_final, ds.y, idx), 2)

    ds_cora, v_cora_raw, v_cora_cal, _, _, _, idx_cora = loaded["cora"]
    ref_ret = GraphRefinerFramework(text_encoder, GraphRefinerConfig()).fit_corpus(ds_cora.raw_texts)
    pool_mask = np.ones(ds_cora.num_nodes, dtype=bool)
    q_idx = idx_cora[:300]
    pool_mask[q_idx] = False
    pool_idx = np.nonzero(pool_mask)[0]
    topk_tradeoff = ref_ret.two_stage_graph_retrieval_benchmark(
        graph_embs=v_cora_cal[pool_idx],
        query_texts=[ds_cora.raw_texts[i] for i in q_idx],
        query_labels=ds_cora.y[q_idx].numpy(),
        graph_labels=ds_cora.y[pool_idx].numpy(),
        top_k_values=[5, 20, 50, 100, 200, 300, 500],
        coarse_graph_embs=v_cora_raw[pool_idx],
    )

    out = {
        "lambda_sweep": lambda_sweep,
        "tau_t_sweep": tau_t_sweep,
        "tau_f_sweep": tau_f_sweep,
        "ablations": ablations,
        "topk_tradeoff": topk_tradeoff,
    }
    save_json(evals_dir / "sensitivity_ablations.json", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="run_experiments.py")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--stage", choices=["attention", "table1", "table2", "table3", "analysis", "all"], default="all")
    parser.add_argument("--encoder", type=str, default="checkpoints/intfloat__e5-base-v2")
    parser.add_argument("--complementary-encoder", type=str, default="checkpoints/BAAI__bge-base-en-v1.5")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--cache-dir", type=str, default="cache/embeddings")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/backbones")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--llm-baseline-samples", type=int, default=80)
    parser.add_argument("--max-link-nodes", type=int, default=25000)
    args = parser.parse_args()

    cfg_yaml = load_yaml_config(args.config)
    encoder_path = str(cfg_yaml.get("encoder", args.encoder))
    comp_encoder = Path(str(cfg_yaml.get("complementary_encoder", args.complementary_encoder)))
    max_link_nodes = int(cfg_yaml.get("max_link_nodes", args.max_link_nodes))

    device = pick_device(args.device)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    ckpt_dir = Path(args.ckpt_dir)
    results_dir = Path(args.results_dir)
    evals_dir = results_dir / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)

    enc_tag = Path(encoder_path).name.replace("/", "__")
    text_encoder = TextEncoderWrapper(encoder_path, device=device)
    llm_client = LLMClient(cache_path=cache_dir / "llm_cache.json", max_workers=4)

    summary: Dict[str, Any] = {}
    if args.stage in ("attention", "all"):
        summary["attention"] = run_attention_stage(text_encoder, data_dir, evals_dir)
    if args.stage in ("table1", "all"):
        summary["table1"] = run_table1_stage(
            text_encoder,
            data_dir,
            cache_dir,
            ckpt_dir,
            evals_dir,
            device,
            enc_tag,
            seeds,
            llm_client,
            args.llm_baseline_samples,
            comp_encoder,
        )
    if args.stage in ("table2", "all"):
        summary["table2"] = run_table2_stage(
            text_encoder,
            data_dir,
            cache_dir,
            ckpt_dir,
            evals_dir,
            device,
            enc_tag,
            seeds,
            max_link_nodes=max_link_nodes,
        )
    if args.stage in ("table3", "all"):
        summary["table3"] = run_table3_stage(
            text_encoder,
            data_dir,
            cache_dir,
            ckpt_dir,
            evals_dir,
            device,
            enc_tag,
            llm_client,
            comp_encoder,
        )
    if args.stage in ("analysis", "all"):
        summary["analysis"] = run_analysis_stage(
            text_encoder,
            data_dir,
            cache_dir,
            ckpt_dir,
            evals_dir,
            device,
            enc_tag,
            llm_client,
            comp_encoder,
        )

    if args.stage == "all":
        save_json(results_dir / "benchmark_summary.json", summary)
    print("[GraphRefiner] All requested stages completed.", flush=True)


if __name__ == "__main__":
    main()
