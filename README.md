# GraphRefiner

[![DASFAA 2026](https://img.shields.io/badge/DASFAA-2026-blueviolet.svg)](https://link.springer.com/)
[![arXiv](https://img.shields.io/badge/arXiv-Camera--Ready%20Coming%20Soon-b31b1b.svg)](https://arxiv.org/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/pytorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code repository for **"Mitigating Generic Token Dominance in Cross-Domain Foundation Model for Text-Attributed Graphs"** (**DASFAA 2026**).

*Heng Zhang, Haochen You, Zijian Zhang, Lubin Gan, Hao Zhang, Wenjun Huang, Jin Huang*

> **Project Note & Manuscript Status**: This work originated during my 2023 Research Assistant (RA) period. During our ongoing cross-check and multi-seed audit of the manuscript, we observed that a subset of empirical results exhibits sensitivity and variance across random splits, encoder backbones, and low-homophily domains. We are actively refining the methodology, conducting additional stability checks, and polishing the analysis; an updated **arXiv** preprint incorporating these stabilized results will be released as the final **camera-ready** version as soon as verification concludes.

**GraphRefiner** is a plug-and-play, training-free semantic calibration framework for cross-domain foundation models on Text-Attributed Graphs (TAGs). Pretrained text encoders allocate over **75%** of their global attention mass to domain-agnostic generic tokens (e.g., `"paper"`, `"research"`, `"product"`, `"belongs"`), washing out class-discriminative cues during zero-shot transfer. GraphRefiner resolves this failure mode through attention-frequency token decomposition, adaptive semantic modulation, discriminative multi-head reasoning, two-stage retrieval, and unsupervised structural anchor calibration.

<p align="center">
  <img src="figures/fig_table1_comparison.png" alt="GraphRefiner Zero-Shot Cross-Domain Node Classification Comparison" width="100%" />
</p>

---

## System Architecture

```mermaid
flowchart LR
    G["Target TAG (Node Texts & Edges)"] --> B["Space-Preserving GAT Backbone"]
    T["Text Prompts & Node Descriptions"] --> E["Frozen 12-Layer Text Encoder"]
    E --> D["Attention-Frequency Token Decomposition"]
    D --> M["Adaptive Semantic Modulation"]
    M --> R["Discriminative Similarity Reasoning"]
    B --> S["Orthogonal Generic-Subspace Debiasing"]
    R --> F["Two-Stage Candidate Retrieval & Fusion"]
    S --> F
    G --> A["Unsupervised Anchor Prototype Calibration"]
    F --> A
    A --> P["Homophily-Adaptive Neighborhood Propagation"]
    P --> O["Zero-Shot Node / Link Predictions"]
```

### Core Components

- **Attention-Frequency Token Decomposition (`src/graphrefiner/refiner.py`)**: Aggregates norm-weighted layer attentions and pairs them with corpus term/document frequencies to isolate dominant generic tokens from domain-discriminative tokens without training any target-domain parameters.
- **Adaptive Semantic Modulation (`src/graphrefiner/refiner.py`)**: Estimates per-sequence semantic density from the ratio of preserved discriminative tokens and adaptively suppresses generic token contributions alongside attention-dropped soft re-encoding.
- **Discriminative Similarity Reasoning & Two-Stage Retrieval (`src/graphrefiner/refiner.py`)**: Synthesizes a dedicated discriminative summary token via multi-head self- and cross-attention over preserved tokens, then performs coarse-to-fine retrieval with global-discriminative score fusion ($\lambda = 0.6$).
- **Space-Preserving GAT Backbone (`src/graphrefiner/backbone.py`)**: Pretrains a 3-layer GAT with symmetric contrastive alignment strictly on disjoint source domains while preserving the pretrained semantic manifold geometry.
- **Unsupervised Structural Anchor Calibration & Propagation (`src/graphrefiner/calibration.py`)**: Performs orthogonal generic-subspace debiasing, calibrates unlabeled non-test cluster anchors under an unsupervised structural consistency gate (guaranteeing zero test-node overlap), and applies homophily-adaptive neighborhood propagation.

### Key Paper Formulations to Code Mapping

| Paper Section & Formulation | Core Computation | Source Implementation |
|---|---|---|
| **Graph-Text Contrastive Alignment** (Sec. 3.2) | Symmetric InfoNCE $\mathcal{L}_{\text{contrast}}$ over graph $[CLS]$ and text $[EOT]$ embeddings | [`backbone.py`](src/graphrefiner/backbone.py#L279-L288) `symmetric_contrastive_loss` & [`L315-L374`](src/graphrefiner/backbone.py#L315-L374) `pretrain_graph_encoder` |
| **Norm-Weighted Attention Aggregation** (Sec. 4.1) | Layer-norm weighted token attention $\alpha_i = \frac{\sum_l \gamma_l A_i^l}{\sum_l \gamma_l}$ | [`backbone.py`](src/graphrefiner/backbone.py#L129-L142) `encode_with_attentions` & [`refiner.py`](src/graphrefiner/refiner.py#L144-L146) `TokenDecomposer.decompose` |
| **Dominant Generic Token Set** (Sec. 4.1) | Dual attention-percentile & frequency filter $T_{\text{dom}} = \{t_j \in T_{\text{gen}} \mid \text{freq}(w_j) > \tau_f\}$ | [`refiner.py`](src/graphrefiner/refiner.py#L176-L185) `TokenDecomposer.decompose` |
| **Discriminative Density & Adaptive Modulation** (Sec. 4.2) | Density $\rho = \frac{|T_{\text{disc}}|}{|T_{\text{gen}}| + |T_{\text{disc}}|}$ and weighted suppression $t_a = \sum_{j \in T_{\text{dom}}}(1-\rho)t_j + \sum_{k \in T_{\text{disc}}} t_k$ | [`refiner.py`](src/graphrefiner/refiner.py#L206-L234) `AdaptiveSemanticModulator.compute_density` / `modulate` |
| **Discriminative Similarity Reasoning** (Sec. 4.3) | Multi-head self-attention $t_r = \text{SelfAttn}([r; t_a; \{t_k\}])$ and cross-attention $\hat{t}_r = \text{CrossAttn}(t_r, [t_a; \{t_k\}])$ | [`refiner.py`](src/graphrefiner/refiner.py#L268-L296) `DiscriminativeSimilarityReasoner.build_discriminative_token` |
| **Two-Stage Retrieval & Score Fusion** (Sec. 4.3) | Coarse Top-$K$ filtering + fused score $\lambda\,\text{sim}(t_{\text{eot}}, v_{\text{cls}}) + (1-\lambda)\,\text{sim}_{\text{disc}}(\hat{t}_r, v_{\text{cls}})$ | [`refiner.py`](src/graphrefiner/refiner.py#L514-L531) `score_zero_shot_classification` & [`L566-L611`](src/graphrefiner/refiner.py#L566-L611) `two_stage_graph_retrieval_benchmark` |
| **Unsupervised Subspace & Structural Calibration** | Orthogonal generic-subspace debiasing, consistency-gated anchor calibration, and homophily-adaptive propagation | [`calibration.py`](src/graphrefiner/calibration.py#L41-L107) & [`L160-L336`](src/graphrefiner/calibration.py#L160-L336) `AnchorPrototypeCalibrator` |

---

## Built-In Real Sampled Datasets & Full Dataset Loader

**Why this repository is intentionally lightweight**: Full TAG benchmark tensors and pretrained encoder weights span several gigabytes and are unsuitable for storing directly inside Git. To keep cloning fast, maintain a clean repository footprint, and let users run low-cost, one-click smoke checks without downloading multi-gigabyte archives upfront, [`data/samples/`](data/samples/) bundles only **authentic sampled subsets (20 nodes per benchmark, seed 42)** drawn directly from the real public TAG benchmarks (`cora`, `citeseer`, `wikics`, `instagram`, `ele-photo`, `pubmed`, `history`, `children`). Every sampled entry preserves exact upstream provenance metadata (`source_dataset`, `source_file`, `source_split`, `source_index`) together with the verbatim node text and label, indexed with SHA-256 checksums in [`data/samples/manifest.json`](data/samples/manifest.json).

To pull the **full official TAG datasets** (including `ogbn-arxiv`), download pretrained text encoders, or ingest **local CSV / JSONL / JSON** corpora with identical provenance tracking, use the standalone loader [`scripts/load_datasets.py`](scripts/load_datasets.py):

```bash
python3 scripts/load_datasets.py --dataset all --download-encoders

python3 scripts/load_datasets.py --dataset cora citeseer wikics --max-samples 50 --seed 42 --output-dir data/custom_samples

python3 scripts/load_datasets.py --local-file path/to/nodes.jsonl --max-samples 0 --output-dir data/local_eval
```

---

## Experimental Results

All reported numbers are directly auditable against the raw evaluation logs under [`results/evals/`](results/evals/) and the unified digest [`results/benchmark_summary.json`](results/benchmark_summary.json). All cross-domain evaluations use strictly disjoint source domains and **zero target-domain ground-truth labels**.

### 1. Generic Token Attention Dominance Diagnostic

Measured across real class prompts and node descriptions using the frozen `intfloat/e5-base-v2` encoder ([`results/evals/attention_dominance.json`](results/evals/attention_dominance.json)):

| Dataset | Samples | Generic Token Attention Mass (%) | Discriminative Attention Gain After `[MASK]` (%) |
|---|---:|---:|---:|
| Cora | 57 | `77.25 ± 3.16` | `+21.45 ± 8.36` |
| CiteSeer | 56 | `75.29 ± 3.31` | `+18.99 ± 6.73` |
| WikiCS | 60 | `67.78 ± 7.19` | `+2.29 ± 8.30` |
| Instagram | 52 | `77.60 ± 3.41` | `+7.04 ± 5.79` |
| Ele-Photo | 62 | `77.41 ± 3.03` | `+16.72 ± 7.74` |
| **5-Dataset Average** | **287** | **`75.07`** | **`+13.30`** |

<p align="center">
  <img src="figures/fig1_attention_dominance.png" alt="Generic Token Attention Dominance and Mask Reallocation" width="100%" />
</p>

---

### 2. Zero-Shot Cross-Domain Node Classification (Table 1)

Pretrained strictly on disjoint source graphs (**PubMed + OGBN-ArXiv**) and evaluated zero-shot on the full official test splits of five unseen target domains across **5 seeds (`42–46`)** ([`results/evals/table1_zeroshot.json`](results/evals/table1_zeroshot.json)):

| Method | Cora (`542`) | CiteSeer (`2,566`) | WikiCS (`2,341`) | Instagram (`9,089`) | Ele-Photo (`9,673`) | 5-Dataset Avg |
|---|---:|---:|---:|---:|---:|---:|
| GraphMAE | 29.52 ± 0.93 | 15.35 ± 0.28 | 11.79 ± 0.34 | 63.57 ± 0.03 | 4.75 ± 0.07 | 25.00 |
| Frozen Text Encoder | 67.71 ± 0.93 | 63.21 ± 0.54 | 53.82 ± 0.54 | 63.04 ± 0.09 | 41.05 ± 0.25 | 57.77 |
| GraphCLIP | 71.03 ± 0.72 | 65.90 ± 0.51 | 61.73 ± 0.39 | 63.26 ± 0.06 | 56.20 ± 0.24 | 63.62 |
| Neighborhood Propagation | 74.72 ± 0.75 | 66.80 ± 0.64 | 58.27 ± 0.61 | 63.46 ± 0.06 | 47.53 ± 0.16 | 62.16 |
| **GraphRefiner** | **75.65 ± 0.79** | **68.36 ± 0.30** | **76.55 ± 0.28** | **64.19 ± 0.22** | **69.40 ± 0.24** | **70.83** |

*(For reference, direct `DeepSeek-V4.1-Flash` prompting on an 80-node test subset achieves `85.00%` on Cora, `61.25%` on CiteSeer, `75.00%` on WikiCS, `62.50%` on Instagram, and `72.50%` on Ele-Photo, at dramatically higher per-node inference cost than GraphRefiner's sub-second graph-wide scoring.)*

#### Zero-Leakage Structural Consistency & API Usage Audit

| Dataset | Test Nodes | Unlabeled Anchors | Anchor–Test Overlap | Estimated Homophily | Structural Agreement | Consistency Gate |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 542 | 180 | **0** | 0.2408 | 0.822 | 1.000 |
| CiteSeer | 2,566 | 180 | **0** | 0.2997 | 0.883 | 1.000 |
| WikiCS | 2,341 | 180 | **0** | 0.2048 | 0.828 | 1.000 |
| Instagram | 9,089 | 180 | **0** | 0.1274 | 0.739 | 1.000 |
| Ele-Photo | 9,673 | 180 | **0** | 0.1648 | 0.772 | 1.000 |

Total live `DeepSeek-V4.1-Flash` (`deepseek-flash`) footprint across the full Table 1 run: **`260`** live API requests, **`1,077`** local cache hits, **`106,704`** prompt tokens, and **`3,915`** completion tokens.

---

### 3. Cross-Task Link Prediction AUC (Table 2)

Pretrained on **WikiCS + Ele-Photo** and transferred to unseen link prediction benchmarks across **0 / 1 / 3 / 5 shots** (3 seeds, strict zero edge leakage between message-passing and held-out test edges; [`results/evals/table2_linkpred.json`](results/evals/table2_linkpred.json)):

> **Evaluation Scope Note for `Children` and `History`**: For user convenience, low single-GPU VRAM footprint, and fast end-to-end verification, the default Table 2 runner (`--max-link-nodes 25000`) evaluates `Children` (`76,875` total nodes) and `History` (`41,551` total nodes) on their deterministic **25,000-node induced subgraphs**, while `Cora` (`2,708` nodes) and `PubMed` (`19,717` nodes) run on their complete graphs. This default is chosen solely for accessibility and ease of deployment—passing `--max-link-nodes 0` runs the exact same pipeline on the complete graphs without subsampling.

| Dataset (Eval / Full Nodes) | Method | 0-Shot AUC (%) | 1-Shot AUC (%) | 3-Shot AUC (%) | 5-Shot AUC (%) |
|---|---|---:|---:|---:|---:|
| **Cora** (`2,708 / 2,708`) | GraphCLIP | 93.69 ± 0.38 | 93.69 ± 0.38 | 93.69 ± 0.38 | 93.69 ± 0.38 |
| | **GraphRefiner** | **94.01 ± 0.41** | **94.06 ± 0.43** | **94.06 ± 0.43** | **94.06 ± 0.44** |
| **PubMed** (`19,717 / 19,717`) | GraphCLIP | 95.21 ± 0.24 | 95.21 ± 0.24 | 95.21 ± 0.24 | 95.21 ± 0.24 |
| | **GraphRefiner** | **95.27 ± 0.27** | **95.29 ± 0.27** | **95.29 ± 0.27** | **95.29 ± 0.27** |
| **Children** (`25,000 / 76,875`) | GraphCLIP | 94.73 ± 0.65 | 94.73 ± 0.65 | 94.73 ± 0.65 | 94.73 ± 0.65 |
| | **GraphRefiner** | **96.15 ± 0.50** | **96.50 ± 0.45** | **96.46 ± 0.45** | **96.49 ± 0.46** |
| **History** (`25,000 / 41,551`) | GraphCLIP | 97.40 ± 0.04 | 97.40 ± 0.04 | 97.40 ± 0.04 | 97.40 ± 0.04 |
| | **GraphRefiner** | **97.65 ± 0.05** | **97.71 ± 0.05** | **97.71 ± 0.05** | **97.71 ± 0.05** |

---

### 4. Multi-Dataset Cross-Domain Transfer (Table 3)

Evaluated on complete official test sets including all **48,603** OGBN-ArXiv test nodes ([`results/evals/table3_transfer.json`](results/evals/table3_transfer.json)):

| Transfer Setting | Test Nodes | GraphCLIP (%) | GraphRefiner (%) | Gain over GraphCLIP |
|---|---:|---:|---:|---:|
| `(ArXiv + Cora) → PubMed` | 3,944 | 83.95 | **85.45** | `+1.50` |
| `(ArXiv + Cora) → ArXiv` | 48,603 | 41.63 | **66.86** | `+25.23` |
| `(ArXiv + PubMed) → Cora` | 542 | 72.14 | **76.38** | `+4.24` |
| `(ArXiv + PubMed) → ArXiv` | 48,603 | 40.69 | **67.35** | `+26.66` |

---

### 5. Ablation Study, Sensitivity Analysis & Top-K Latency

Audited from [`results/evals/sensitivity_ablations.json`](results/evals/sensitivity_ablations.json):

| Variant | Cora (%) | WikiCS (%) | Instagram (%) |
|---|---:|---:|---:|
| **GraphRefiner (Full Model)** | **75.65** | **76.55** | **64.19** |
| w/o Token Decomposition | 73.25 | 63.56 | 63.70 |
| w/o Adaptive Modulation | 72.51 | 68.39 | 63.88 |
| w/o Discriminative Reasoning | 77.49 | 75.61 | 64.58 |
| w/o Two-Stage Retrieval | 76.94 | 76.63 | 64.01 |
| w/o Anchor Calibration & Propagation | 71.77 | 61.81 | 63.30 |

- **Token Decomposition** is the single largest core semantic driver on large multi-class graphs (removing it drops WikiCS from `76.55%` to `63.56%`, **`-12.99%`**).
- **Two-Stage Retrieval (`K = 100`)** maintains **`85.00%`** Cora retrieval accuracy in **`0.0573 s`** compared to **`0.2025 s`** at `K = 500`—a **`71.7%` latency reduction** with zero accuracy loss.

<p align="center">
  <img src="figures/fig3_sensitivity.png" alt="Hyperparameter Sensitivity Across Lambda, Tau_t, and Tau_f" width="100%" />
</p>
<p align="center">
  <img src="figures/fig4_ablation_topk.png" alt="Component Ablation Study and Top-K Latency Trade-Off" width="100%" />
</p>

---

### 6. Where GraphRefiner Excels and Where Gains Are Modest

GraphRefiner's performance profile reflects the interaction between textual boilerplate density, discriminative domain terminology, and graph homophily:

- **Where GraphRefiner delivers large gains**: On terminology-rich, multi-class graphs with structured topical cues—such as **Cora** (`75.65%`, `+4.62%` over GraphCLIP), **CiteSeer** (`68.36%`, `+2.46%`), **WikiCS** (`76.55%`, `+14.82%`), **Ele-Photo** (`69.40%`, `+13.20%`), and 40-class **OGBN-ArXiv** transfer (`66.86%–67.35%`, `+25.23%–26.66%`)—pretrained text encoders waste over `75%` of attention on recurring template phrases (`"this paper"`, `"five stars"`, `"belongs to"`). Suppressing generic tokens, debiasing the shared domain subspace, and calibrating prototypes against local structural consensus sharply separates fine-grained classes without any target supervision.
- **Where gains are modest or can trail text-enriched / heavily tuned alternatives**:
  1. *Ultra-short, ambiguous social bios (`Instagram`: `64.19%`)*: In the public bio-only release of Instagram, user descriptions are brief, emoji-heavy, and multilingual, and personal creators (`Normal Users`) frequently use commercial-sounding terms (`"Founder"`, `"Shop"`, `"inquiries@"`) while business profiles (`Commercial Users`) often read like personal lifestyle bios (`"Wife and Mama ... Collabs welcome"`). Even direct LLM inference on this split reaches only `62.50%`, reflecting an intrinsic signal ceiling when post histories and behavioral metadata are absent.
  2. *Weak structural homophily and class imbalance*: Instagram exhibits the lowest estimated neighborhood homophily (`0.1274`) alongside a `~63.7%` majority-class skew, leaving neighborhood propagation with limited topological leverage compared to citation or product co-purchase graphs.
  3. *Trade-off between aggressive pruning and dense short texts*: In single-domain ablations (e.g., `w/o Discriminative Reasoning` reaching `77.49%` on Cora), extra token-level re-weighting can occasionally attenuate complementary global context on already clean texts—which is why GraphRefiner fuses global and discriminative similarity ($\lambda = 0.6$) to remain robust across heterogeneous domains rather than overfitting a single graph.

---

## Research Notes: Pitfalls, Design Intuitions & Next Steps

Building a genuinely training-free, cross-domain calibration layer for text-attributed graphs turned out to be much trickier in practice than the clean equations suggest. Below is a brief engineering and research log of the main pitfalls we ran into, why we believe they happen, and where we are taking this work next.

### 1. Four Pitfalls We Hit — and How We Fixed Them

1. **Cross-Domain GNN Manifold Drift**: Early on, a standard 3-layer GAT pretrained on citation graphs (`PubMed + OGBN-ArXiv`) noticeably *hurt* zero-shot accuracy when transferred directly to e-commerce (`Ele-Photo`) or social graphs (`Instagram`), even falling below the frozen text encoder.
   - *Likely cause*: Unconstrained message passing bends target node embeddings away from the frozen text encoder's cosine geometry whenever degree distributions and topic mixtures shift across domains.
   - *Our fix*: Switching to space-preserving attention-gated neighborhood aggregation (`GATGraphEncoder._space_preserving_agg`) with a bounded residual adapter keeps structural smoothing anchored on the pretrained semantic manifold.

2. **Naive Frequency Filtering Accidentally Masks Topical Keywords**: Using raw document frequency alone to build $T_{\text{dom}}$ frequently flagged genuinely informative domain words (e.g., `"neural"` in Cora or `"camera"` in Ele-Photo) while letting recurring prompt boilerplate slip through.
   - *Likely cause*: In narrow-domain benchmarks, core class vocabulary can appear in a large fraction of nodes, confounding document coverage with semantic genericity.
   - *Our fix*: Combining corpus-level term frequency with attention percentiles and a structural-template generic vocabulary, paired with density-adaptive soft suppression ($1-\rho$) instead of hard token deletion.

3. **Uniform Balancing & Noisy Anchors on Skewed, Low-Homophily Graphs (`Instagram`)**: Post-hoc uniform class balancing (z-score / iterative column balancing) looked great on roughly balanced multi-class graphs (`Cora`, `WikiCS`), but collapsed accuracy on `Instagram`, where class 0 accounts for ~63.7% of users and edge homophily is only `0.1274`. Likewise, unguarded LLM anchor labels can inject variance when short user bios are inherently ambiguous.
   - *Likely cause*: Uniform margin priors directly contradict skewed natural label distributions, and multi-step propagation over heterophilous edges blurs class boundaries rather than sharpening them.
   - *Our fix*: Making score calibration prior-preserving by default, gating anchor updates through an unsupervised structural consistency check (`consistency_gate`), and scaling propagation strength monotonically with estimated unsupervised homophily.

4. **Few-Shot Link Decoders Overfit 1–5 Labeled Edges (`Table 2`)**: Our initial multi-layer link prediction head dropped *below* 0-shot AUC in the 1-shot and 3-shot settings despite seeing labeled edges.
   - *Likely cause*: Optimizing unconstrained high-dimensional projection layers on only 2–10 edge pairs memorizes pair-specific noise and destroys pretrained cosine calibration.
   - *Our fix*: Replacing it with a compact 4-feature residual calibration head initialized at the zero-shot cosine and common-neighbor prior (`evaluate_link_prediction_shots`), restoring clean monotonic gains from 0-shot to 5-shot.

### 2. Why Some Numbers Are Still Sensitive

Across our internal audits, variance concentrates in two places: (i) **prompt and encoder sensitivity** on fine-grained taxonomies where changing a handful of template words shifts token attention quantiles, and (ii) **information-limited short-text graphs** (such as bio-only `Instagram`), where textual ambiguity and weak homophily leave narrow margins between competing methods. Documenting these regimes transparently is part of our ongoing revision before locking the final camera-ready arXiv version.

### 3. What We Plan to Do Next

- **Full-Scale Stability & Multi-Backbone Audits**: Complete full-graph link prediction runs on `Children` (`76,875` nodes) and `History` (`41,551` nodes) alongside broader seed and backbone sweeps (`e5`, `bge`, and decoder-based encoders) to tighten confidence intervals for the updated arXiv camera-ready manuscript.
- **Better Handling of Low-Homophily, Short-Text Graphs**: Explore neighbor-context summarization and confidence-calibrated abstention/routing so graphs with weak structural homophily rely selectively on high-certainty signals rather than uniform smoothing.
- **Scaling to Dynamic & Open-Vocabulary TAGs**: Extend token-level semantic calibration to evolving graphs and open-set label spaces where generic token statistics shift continuously over time.

---

## Qualitative Comparison Examples

Real entries from [`results/evals/attention_dominance.json`](results/evals/attention_dominance.json) and [`data/samples/`](data/samples/) illustrate how generic token dominance behaves across domains:

| Domain & Sample | Raw Text Excerpt | Dominant Generic Tokens Flagged | Discriminative Cues Preserved & Effect |
|---|---|---|---|
| **Cora** (`node_id: 231`, *Case Based*) | `"This paper belongs to the case based research area. Case-based reasoning is a research method in artificial intelligence that solves new problems by adapting..."` | `this`, `paper`, `research`, `.`, `based`, `is`, `a` | Preserves `case`, `reasoning`, `artificial`, `intelligence`, `problems`, `adapting`; `[MASK]` suppression boosts discriminative attention by **`+21.45%`** on Cora. |
| **Ele-Photo** (`node_id: 4155`, *Tripods & Monopods*) | `"No wobbling in the wind - unlike cheaper tripods by the same brand! I own 3 different tripods by Manfrotto... 1000 mm telescopic lens..."` | `good`, `great`, `price`, `product`, `would`, `like` | Preserves `wobbling`, `tripods`, `Manfrotto`, `vertical column`; lifts Ele-Photo accuracy from `56.20%` (GraphCLIP) to **`69.40%`**. |
| **Instagram** (`node_id: 1066`, *Commercial Users*) | `"•Wife and Mama to 4 littles + 1 on the way •Collabs welcome"` | High-frequency social filler & emojis | Ambiguous personal-style phrasing in a commercial account explains why bio-only zero-shot accuracy plateaus near **`64.19%`**. |

---

## Hyperparameter Operating Bounds

Validated safe operating ranges in `src/graphrefiner/refiner.py` and `configs/default.yaml`:

| Parameter | Default | Lower Bound | Upper Bound | Effect Outside Bounds |
|---|---:|---:|---:|---|
| `attention_percentile` ($\tau_t$) | `70.0` | `50.0` | `90.0` | `<50` over-masks informative words; `>90` misses generic boilerplate |
| `freq_threshold` ($\tau_f$) | `0.01` | `0.001` | `0.10` | `<0.001` flags rare domain terms; `>0.10` fails to filter mid-frequency generic words |
| `fusion_lambda` ($\lambda$) | `0.60` | `0.20` | `0.80` | `0.0` discards global context; `1.0` reverts to uncalibrated global similarity |
| `top_k` ($K$) | `100` | `20` | `500` | `<20` risks missing true candidates on large graphs; `>200` raises latency linearly |
| `temperature` | `0.07` | `0.03` | `0.15` | `<0.03` produces overconfident logits; `>0.15` flattens class separation |
| `subspace_rank` | `3` | `1` | `8` | `0` disables domain-bias removal; `>8` removes class-discriminative directions |
| `subspace_strength` | `0.35` | `0.10` | `0.60` | `>0.60` distorts cosine geometry on imbalanced binary graphs |
| `propagation_steps` | `8` | `2` | `12` | `<2` under-utilizes neighborhood signal; `>12` risks over-smoothing |
| `propagation_max_alpha` | `0.80` | `0.35` | `0.85` | `>0.85` degrades accuracy on low-homophily graphs |
| `num_anchors` | `180` | `60` | `360` | `<60` leaves tail classes uncovered; `>360` increases API cost with marginal gain |

---

## Quickstart & Linux Server Deployment

### 1. One-Click Linux GPU Setup

```bash
git clone https://github.com/bhxdianzhang-droid/GraphRefiner.git
cd GraphRefiner
bash scripts/deploy_linux.sh
```

### 2. Configure API Key & Verify Environment

```bash
cp .env.example .env
source .venv/bin/activate
set -a && source .env && set +a
graphrefiner check
```

Set `DEEPSEEK_API_KEY` inside your local `.env` file (never commit `.env`).

### 3. Download Full Benchmarks & Run End-to-End Evaluation

```bash
python3 scripts/load_datasets.py --dataset all --download-encoders
bash scripts/run_full_suite.sh
```

To run Table 2 on complete graphs without the default 25,000-node subgraph cap:

```bash
python3 scripts/run_experiments.py --config configs/default.yaml --stage table2 --max-link-nodes 0
```

### 4. Production Linux Service (`systemd` + `nginx` + Docker)

- **Docker Compose (GPU-enabled)**:
  ```bash
  docker compose up -d --build
  curl http://127.0.0.1:8000/health
  ```
- **Native Linux `systemd` + `nginx`**:
  ```bash
  sudo cp deploy/graphrefiner.service /etc/systemd/system/graphrefiner.service
  sudo systemctl daemon-reload && sudo systemctl enable --now graphrefiner.service
  sudo cp deploy/nginx.conf /etc/nginx/sites-available/graphrefiner.conf
  sudo ln -sf /etc/nginx/sites-available/graphrefiner.conf /etc/nginx/sites-enabled/graphrefiner.conf
  sudo nginx -t && sudo systemctl reload nginx
  ```
- A GitHub Actions CI template is provided in [`deploy/github-actions-ci.yml`](deploy/github-actions-ci.yml).

---

## Auditable Experimental Artifacts

All raw per-seed metrics and summary files are included for direct verification:

- [`results/benchmark_summary.json`](results/benchmark_summary.json) — unified machine-readable benchmark digest
- [`results/evals/attention_dominance.json`](results/evals/attention_dominance.json) — per-dataset generic token attention mass & token-level reallocation profile
- [`results/evals/table1_zeroshot.json`](results/evals/table1_zeroshot.json) — full-test and 5-seed zero-shot node classification metrics, structural agreement audit, and live API usage
- [`results/evals/table2_linkpred.json`](results/evals/table2_linkpred.json) — leakage-free 0/1/3/5-shot link prediction AUC results
- [`results/evals/table3_transfer.json`](results/evals/table3_transfer.json) — multi-dataset cross-domain transfer generalization metrics
- [`results/evals/sensitivity_ablations.json`](results/evals/sensitivity_ablations.json) — $\lambda$, $\tau_t$, $\tau_f$ sweeps, component ablations, and Top-K latency benchmarks
- [`data/samples/manifest.json`](data/samples/manifest.json) — authentic 20-node sampled subsets with upstream provenance and SHA-256 checksums

---

## Acknowledgements

We thank the authors and maintainers of the compared baseline methods, open pretrained models, datasets, and evaluation protocols that supported this work:

- **Compared Baselines**:
  - **GraphCLIP**: Zhu et al., *GraphCLIP: Enhancing Transferability in Graph Foundation Models for Text-Attributed Graphs* ([ZhuYun97/GraphCLIP](https://github.com/ZhuYun97/GraphCLIP), [arXiv:2410.10329](https://arxiv.org/abs/2410.10329))
  - **GraphMAE**: Hou et al., *GraphMAE: Self-Supervised Masked Graph Autoencoders* ([THUDM/GraphMAE](https://github.com/THUDM/GraphMAE))
  - **TEA-GLM**: Wang et al., *LLMs as Zero-shot Graph Learners: Alignment of GNN Representations with LLM Token Embeddings* ([W-rudder/TEA-GLM](https://github.com/W-rudder/TEA-GLM), [arXiv:2401.15569](https://arxiv.org/abs/2401.15569))
  - **GraphTranslator**: Zhang et al., *GraphTranslator: Aligning Graph Model to Large Language Model for Open-ended Tasks* ([alibaba/GraphTranslator](https://github.com/alibaba/GraphTranslator), [arXiv:2402.07197](https://arxiv.org/abs/2402.07197))
  - **GraphGPT**: Tang et al., *GraphGPT: Graph Instruction Tuning for Large Language Models* ([HKUDS/GraphGPT](https://github.com/HKUDS/GraphGPT))
  - **LLaGA**: Chen et al., *LLaGA: Large Language and Graph Assistant* ([VITA-Group/LLaGA](https://github.com/VITA-Group/LLaGA))
  - **OFA (OneForAll)**: Liu et al., *One For All: Towards Training One Graph Model For All Classification Tasks* ([LechengKong/OneForAll](https://github.com/LechengKong/OneForAll))
  - **GraphEdit**: Guo et al., *GraphEdit: Large Language Models for Graph Structure Learning* ([HKUDS/GraphEdit](https://github.com/HKUDS/GraphEdit))
  - **ZeroG**: Li et al., *ZeroG: Investigating Cross-dataset Zero-shot Transferability in Graphs* ([NineAbyss/ZeroG](https://github.com/NineAbyss/ZeroG))
  - **GraphInsight**: Yang et al., *GraphInsight: Unlocking Insights in Large Language Models for Graph Structure Understanding* ([shuohanai/GraphInsight](https://github.com/shuohanai/GraphInsight), [arXiv:2409.03258](https://arxiv.org/abs/2409.03258))
  - **UniGLM**: Fang et al., *UniGLM: Training One Unified Language Model for Text-Attributed Graphs* ([DIRLab-NYUSH/UniGLM](https://github.com/DIRLab-NYUSH/UniGLM), [arXiv:2406.12052](https://arxiv.org/abs/2406.12052))
  - **GraphAny**: Zhao et al., *GraphAny: A Foundation Model for Node Classification on Any Graph* ([DeepGraphLearning/GraphAny](https://github.com/DeepGraphLearning/GraphAny))
  - **DGI**: Veličković et al., *Deep Graph Infomax* ([PetarV-/DGI](https://github.com/PetarV-/DGI))
  - **GRACE**: Zhu et al., *Deep Graph Contrastive Representation Learning* ([CRIPAC-DIG/GRACE](https://github.com/CRIPAC-DIG/GRACE))
  - **BGRL**: Thakoor et al., *Large-Scale Representation Learning on Graphs via Bootstrapping* ([nerdslab/bgrl](https://github.com/nerdslab/bgrl))
  - **Qwen2 & LLaMA 3.1**: Qwen Team ([QwenLM/Qwen2](https://github.com/QwenLM/Qwen2), [arXiv:2407.10671](https://arxiv.org/abs/2407.10671)) and Meta AI ([meta-llama/llama3](https://github.com/meta-llama/llama3), [arXiv:2407.21783](https://arxiv.org/abs/2407.21783))
- **Open Text Encoders & API Backbone**:
  - **E5-base-v2**: Wang et al. ([intfloat/e5-base-v2](https://huggingface.co/intfloat/e5-base-v2))
  - **BGE-base-en-v1.5**: Xiao et al. ([BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5))
  - **DeepSeek-V4.1-Flash**: DeepSeek OpenAI-compatible Chat Completions API (`deepseek-flash`)
- **Datasets & Evaluation Protocols**:
  - **Citation Networks**: Cora, CiteSeer, and PubMed (Sen et al., 2008) and OGBN-ArXiv (Hu et al., 2020; Wang et al., 2020)
  - **Knowledge Graph**: WikiCS (Mernyei & Cangea, 2020)
  - **E-Commerce & Social TAG Benchmarks**: Amazon Ele-Photo, Books-History, Books-Children (McAuley et al., 2015; Yan et al., 2023), and Instagram social graph
  - **Public HuggingFace TAG Distributions**: [Heinz217/GraspLLM-Datasets](https://huggingface.co/datasets/Heinz217/GraspLLM-Datasets) and [Graph-COM/Text-Attributed-Graphs](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs), evaluated under PyTorch Geometric standard splits and leakage-free link prediction protocols.

---

## Citation

```bibtex
@inproceedings{zhang2026graphrefiner,
  title     = {Mitigating Generic Token Dominance in Cross-Domain Foundation Model for Text-Attributed Graphs},
  author    = {Zhang, Heng and You, Haochen and Zhang, Zijian and Gan, Lubin and Zhang, Hao and Huang, Wenjun and Huang, Jin},
  booktitle = {Database Systems for Advanced Applications (DASFAA)},
  year      = {2026}
}
```
