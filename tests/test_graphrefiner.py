from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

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
from graphrefiner.backbone import GATGraphEncoder, TextAttentionOutput, symmetric_contrastive_loss
from graphrefiner.calibration import (
    AnchorPrototypeCalibrator,
    apply_orthogonal_subspace_debiasing,
    compute_generic_subspace,
    estimate_unsupervised_homophily,
    homophily_adaptive_propagation,
    prior_preserving_calibration,
)
from graphrefiner.cli import _cmd_check
from graphrefiner.datasets import sample_link_prediction_split
from graphrefiner.llm_client import LLMClient
from graphrefiner.refiner import (
    AdaptiveSemanticModulator,
    DiscriminativeSimilarityReasoner,
    TokenDecomposer,
)
from scripts.load_datasets import load_local_file


def _mock_attention_output(B: int = 2, L: int = 4, S: int = 8, D: int = 64) -> TextAttentionOutput:
    torch.manual_seed(0)
    toks = [
        ["[CLS]", "this", "paper", "studies", "markov", "chains", "method", "[SEP]"],
        ["[CLS]", "the", "research", "introduces", "backpropagation", "neural", "paper", "[SEP]"],
    ][:B]
    attns = torch.full((B, L, S), 0.05)
    attns[:, :, 1] = 0.20
    attns[:, :, 2] = 0.30
    attns[:, :, 6] = 0.20
    attns = attns / attns.sum(dim=-1, keepdim=True)
    norms = torch.linspace(1.0, 2.0, L).unsqueeze(0).expand(B, -1)
    token_embs = torch.randn(B, S, D)
    global_emb = torch.nn.functional.normalize(token_embs.mean(dim=1), p=2, dim=-1)
    mask = torch.ones((B, S), dtype=torch.long)
    ids = torch.arange(S).unsqueeze(0).expand(B, -1)
    return TextAttentionOutput(
        global_emb=global_emb,
        token_embs=token_embs,
        attention_mask=mask,
        layer_attentions=attns,
        layer_global_norms=norms,
        input_ids=ids,
        tokens_list=toks,
    )


def test_token_decomposer_identifies_dominant_generic_tokens():
    corpus = [
        "this paper presents a research method for graphs",
        "the paper evaluates a new research method on datasets",
        "this paper proposes another method in machine learning research",
        "the study of markov chains in probabilistic models",
    ] * 10
    dec = TokenDecomposer(attention_percentile=65.0, freq_threshold=0.01).fit_corpus_frequencies(corpus)
    out = _mock_attention_output()
    res = dec.decompose(out)

    assert res["t_dom_mask"][0, 2].item() is True
    assert res["t_preserved_mask"][0, 4].item() is True
    assert res["t_preserved_mask"][1, 4].item() is True


def test_adaptive_modulation_and_discriminative_reasoning():
    corpus = ["this paper method research"] * 20
    dec = TokenDecomposer(attention_percentile=65.0, freq_threshold=0.01).fit_corpus_frequencies(corpus)
    out = _mock_attention_output(D=64)
    decomp = dec.decompose(out)

    mod = AdaptiveSemanticModulator()
    t_a, rho = mod.modulate(out, decomp, enable_adaptive=True)
    assert t_a.shape == (2, 64)
    assert torch.allclose(t_a.norm(dim=-1), torch.ones(2), atol=1e-4)
    assert ((rho >= 0.1) & (rho <= 0.95)).all()

    reasoner = DiscriminativeSimilarityReasoner(hidden_dim=64, num_heads=8)
    t_hat_r = reasoner.build_discriminative_token(t_a, out.token_embs, decomp["t_preserved_mask"], decomp["alpha"])
    assert t_hat_r.shape == (2, 64)
    assert torch.allclose(t_hat_r.norm(dim=-1), torch.ones(2), atol=1e-4)


def test_gat_encoder_and_contrastive_loss():
    torch.manual_seed(42)
    enc = GATGraphEncoder(in_dim=64, hidden_dim=32, out_dim=64, heads=4)
    x = torch.randn(20, 64)
    ei = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], dtype=torch.long)
    v = enc(x, ei)
    assert v.shape == (20, 64)
    loss = symmetric_contrastive_loss(v, x, temperature=0.07)
    assert torch.isfinite(loss) and loss.item() > 0


def test_calibration_subspace_homophily_and_prior_preserving():
    torch.manual_seed(7)
    c0 = torch.randn(20, 32) * 0.1 + torch.tensor([1.0] * 16 + [-1.0] * 16)
    c1 = torch.randn(20, 32) * 0.1 + torch.tensor([-1.0] * 16 + [1.0] * 16)
    embs = torch.cat([c0, c1], dim=0)
    src = list(range(0, 19)) + list(range(1, 20)) + list(range(20, 39)) + list(range(21, 40))
    dst = list(range(1, 20)) + list(range(0, 19)) + list(range(21, 40)) + list(range(20, 39))
    ei = torch.tensor([src, dst], dtype=torch.long)

    h = estimate_unsupervised_homophily(embs, ei)
    assert h > 0.5

    mu, basis = compute_generic_subspace(embs, rank=2)
    debiased = apply_orthogonal_subspace_debiasing(embs, mu, basis, strength=0.4)
    assert debiased.shape == embs.shape

    logits = torch.randn(40, 4) * 0.2
    prop_logits = homophily_adaptive_propagation(logits, ei, homophily_score=h)
    assert prop_logits.shape == logits.shape and torch.isfinite(prop_logits).all()

    cal = prior_preserving_calibration(logits, zscore_weight=0.2, balance_iters=2, balance_weight=0.2)
    assert cal.shape == logits.shape and torch.isfinite(cal).all()


def test_anchor_selection_strictly_excludes_test_mask():
    torch.manual_seed(0)
    embs = torch.randn(300, 32)
    ei = torch.tensor([list(range(299)), list(range(1, 300))], dtype=torch.long)
    test_mask = torch.zeros(300, dtype=torch.bool)
    test_mask[150:] = True
    calibrator = AnchorPrototypeCalibrator(LLMClient(api_key=""), num_anchors=60, seed=42)
    anchors = calibrator.select_unlabeled_anchors(embs, ei, test_mask)
    assert len(anchors) == 60
    assert (anchors < 150).all()


def test_link_prediction_split_and_evaluators():
    src, dst = [], []
    for i in range(120):
        for j in [(i + 1) % 120, (i + 2) % 120, (i + 7) % 120]:
            src.extend([i, j])
            dst.extend([j, i])
    ei = torch.tensor([src, dst], dtype=torch.long)
    split = sample_link_prediction_split(ei, num_nodes=120, seed=42, num_test_pos=30)

    mp_set = set(zip(split["mp_edge_index"][0].tolist(), split["mp_edge_index"][1].tolist()))
    for u, v in split["test_pos"].tolist():
        assert (u, v) not in mp_set and (v, u) not in mp_set
    for u, v in split["train_pos"].tolist():
        assert (u, v) not in mp_set and (v, u) not in mp_set

    torch.manual_seed(0)
    embs = torch.randn(120, 32)
    aucs = evaluate_link_prediction_shots(
        embs, embs, split, num_nodes=120, shots=(0, 1), epochs=5, device="cpu", seed=42
    )
    assert "0-shot" in aucs and "1-shot" in aucs

    scores = torch.tensor([[2.0, 0.1], [0.2, 1.5], [1.2, 0.3]])
    labels = torch.tensor([0, 1, 0])
    assert evaluate_zero_shot_accuracy(scores, labels, np.array([0, 1, 2])) == 100.0

    gmae = GraphMAEBaseline(in_dim=32, hidden_dim=16)
    z = gmae.fit_and_embed(embs, ei, epochs=2, device="cpu", seed=42)
    assert z.shape == (120, 32)


def test_local_dataset_loader_and_cli_check(tmp_path: Path, capsys):
    jsonl_path = tmp_path / "toy.jsonl"
    rows = [{"node_id": i, "text": f"sample text {i}", "label_id": i % 3} for i in range(12)]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    payload = load_local_file(jsonl_path, max_samples=5, seed=42, split_name="eval")
    assert payload["total_source_rows"] == 12
    assert payload["sampled_rows"] == 5
    assert all("source_dataset" in it and "source_split" in it and "source_index" in it for it in payload["items"])

    csv_path = tmp_path / "toy.csv"
    csv_path.write_text("node_id,text,label_id\n0,alpha,0\n1,beta,1\n", encoding="utf-8")
    csv_payload = load_local_file(csv_path, max_samples=0, seed=42)
    assert csv_payload["sampled_rows"] == 2
    assert csv_payload["items"][1]["record"]["text"] == "beta"

    assert _cmd_check(skip_api=True) == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["package"] == "graphrefiner"
