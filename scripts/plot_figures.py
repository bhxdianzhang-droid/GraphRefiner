from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 200,
        }
    )


def plot_fig1(evals_dir: Path, figures_dir: Path) -> None:
    p = evals_dir / "attention_dominance.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    prof = data.get("fig1_example_profile")
    per_ds = data["per_dataset"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.55, 1.0]})

    if prof:
        toks = prof["tokens"]
        orig = prof["orig_attention"]
        masked = prof["masked_attention"]
        x = np.arange(len(toks))
        axes[0].plot(x, orig, "-o", color="#2c3e50", lw=1.6, ms=4, label="Original Global Attention")
        axes[0].plot(x, masked, "--o", color="#c0392b", lw=1.6, ms=4, label="After [MASK] Generic Suppression")
        for i, is_dom in enumerate(prof["is_dominant_generic"]):
            if is_dom:
                axes[0].axvspan(i - 0.35, i + 0.35, color="#f39c12", alpha=0.16)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(toks, rotation=50, ha="right", fontsize=8)
        axes[0].set_ylabel("Aggregated Attention Weight")
        axes[0].set_title("Token-Level Attention Reallocation (Shaded = Dominant Generic)")
        axes[0].legend(frameon=False, fontsize=9)

    names = list(per_ds.keys())
    gen_pct = [per_ds[n]["generic_attention_pct"] for n in names]
    gain_pct = [per_ds[n]["discriminative_gain_after_mask_pct"] for n in names]
    x2 = np.arange(len(names))
    w = 0.36
    axes[1].bar(x2 - w / 2, gen_pct, w, color="#34495e", label="Generic Token Attn (%)")
    axes[1].bar(x2 + w / 2, gain_pct, w, color="#c0392b", label="Disc. Attn Gain w/ Mask (%)")
    axes[1].axhline(70.0, color="#34495e", ls=":", lw=1.0, alpha=0.7)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([n.upper() for n in names], fontsize=9)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 98)
    axes[1].set_title("Generic Token Dominance Across 5 TAG Benchmarks")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(figures_dir / "fig1_attention_dominance.png", bbox_inches="tight")
    plt.close()


def plot_table1(evals_dir: Path, figures_dir: Path) -> None:
    p = evals_dir / "table1_zeroshot.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))["datasets"]
    names = ["cora", "citeseer", "wikics", "instagram", "ele-photo"]
    labels = ["Cora", "CiteSeer", "WikiCS", "Instagram", "Ele-Photo"]

    frozen_txt = [data[n]["Frozen Text Encoder"]["full_test_acc"] for n in names]
    graphclip = [data[n]["GraphCLIP"]["full_test_acc"] for n in names]
    nbprop = [data[n]["Neighborhood Propagation"]["full_test_acc"] for n in names]
    full = [data[n]["GraphRefiner"]["full_test_acc"] for n in names]

    x = np.arange(len(names))
    w = 0.20
    fig, ax = plt.subplots(figsize=(11.6, 4.8))
    ax.bar(x - 1.5 * w, frozen_txt, w, label="Frozen Text Encoder", color="#bdc3c7")
    ax.bar(x - 0.5 * w, graphclip, w, label="GraphCLIP", color="#7f8c8d")
    ax.bar(x + 0.5 * w, nbprop, w, label="Neighborhood Propagation", color="#5dade2")
    ax.bar(x + 1.5 * w, full, w, label="GraphRefiner", color="#c0392b")

    for i in range(len(names)):
        ax.text(
            x[i] + 1.5 * w,
            full[i] + 0.8,
            f"{full[i]:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#c0392b",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Zero-Shot Node Classification Accuracy (%)")
    ax.set_ylim(35, max(full) + 12)
    ax.set_title("Zero-Shot Cross-Domain Node Classification Across 5 TAG Benchmarks")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=9)
    plt.tight_layout()
    plt.savefig(figures_dir / "fig_table1_comparison.png", bbox_inches="tight")
    plt.close()


def plot_fig3_fig4(evals_dir: Path, figures_dir: Path) -> None:
    p = evals_dir / "sensitivity_ablations.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    colors = {
        "cora": "#c0392b",
        "wikics": "#2980b9",
        "instagram": "#27ae60",
        "ele-photo": "#8e44ad",
        "citeseer": "#d35400",
    }
    for name, d in data["lambda_sweep"].items():
        xs = [float(k) for k in d.keys()]
        ys = list(d.values())
        axes[0].plot(xs, ys, "-o", lw=1.8, ms=4.5, color=colors.get(name, "#333333"), label=name)
    axes[0].axvline(0.6, ls="--", color="gray", alpha=0.6)
    axes[0].set_xlabel(r"Fusion Weight $\lambda$")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title(r"Sensitivity of Fusion Weight $\lambda$")
    axes[0].legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.56), fontsize=8)

    for name, d in data["tau_t_sweep"].items():
        xs = [float(k) for k in d.keys()]
        ys = list(d.values())
        axes[1].plot(xs, ys, "-s", lw=1.8, ms=4.5, color=colors.get(name, "#333333"), label=name)
    axes[1].axvline(70, ls="--", color="gray", alpha=0.6)
    axes[1].set_xlabel(r"Attention Threshold $\tau_t$ (Percentile)")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title(r"Sensitivity of Attention Threshold $\tau_t$")
    axes[1].legend(frameon=False, fontsize=8)

    tf_d = data["tau_f_sweep"]
    xs = list(tf_d.keys())
    ys = list(tf_d.values())
    axes[2].plot(range(len(xs)), ys, "-^", lw=2.0, ms=6, color="#2c3e50")
    axes[2].set_xticks(range(len(xs)))
    axes[2].set_xticklabels(xs)
    axes[2].set_xlabel(r"Frequency Threshold $\tau_f$")
    axes[2].set_ylabel("Average Accuracy (%)")
    axes[2].set_title(r"Sensitivity of Frequency Threshold $\tau_f$")
    plt.tight_layout()
    plt.savefig(figures_dir / "fig3_sensitivity.png", bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    abl = data["ablations"]
    variants = [
        "Full Model",
        "w/o Token Decomposition",
        "w/o Adaptive Modulation",
        "w/o Discriminative Reasoning",
        "w/o Two-Stage Retrieval",
        "w/o Anchor Calibration & Propagation",
    ]
    short_lbl = [
        "Full\nModel",
        "w/o Token\nDecomp.",
        "w/o Adapt.\nMod.",
        "w/o Disc.\nReason.",
        "w/o Two-Stage\nRetrieval",
        "w/o Anchor &\nPropagation",
    ]
    x = np.arange(len(variants))
    w = 0.25
    for j, (ds_n, ds_lbl, col) in enumerate([("cora", "Cora", "#c0392b"), ("wikics", "WikiCS", "#f39c12"), ("instagram", "Instagram", "#2980b9")]):
        vals = [abl[ds_n][v] for v in variants]
        axes[0].bar(x + (j - 1) * w, vals, w, label=ds_lbl, color=col)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_lbl, fontsize=8.2)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(50, 88)
    axes[0].set_title("Component Ablation Study Across Benchmarks")
    axes[0].legend(frameon=False, ncol=3, loc="upper center", fontsize=8.5)

    tk = data["topk_tradeoff"]
    ks = [r["top_k"] for r in tk]
    accs = [r["accuracy"] for r in tk]
    times = [r["inference_time_sec"] for r in tk]
    ax_l = axes[1]
    ax_r = ax_l.twinx()
    l1 = ax_l.plot(ks, accs, "-o", color="#c0392b", lw=2.0, label="Retrieval Accuracy (%)")
    l2 = ax_r.plot(ks, times, "--s", color="#2980b9", lw=2.0, label="Inference Time (s)")
    ax_l.axvline(100, ls=":", color="gray", alpha=0.7)
    ax_l.set_xlabel("Top-K Candidate Size")
    ax_l.set_ylabel("Accuracy (%)", color="#c0392b")
    ax_r.set_ylabel("Inference Time (s)", color="#2980b9")
    ax_l.set_ylim(78, 90)
    ax_l.set_title("Trade-off Between Accuracy and Inference Latency")
    lines = l1 + l2
    ax_l.legend(lines, [ln.get_label() for ln in lines], loc="lower right", frameon=False, fontsize=8.5)
    ax_r.spines["top"].set_visible(False)

    plt.tight_layout()
    plt.savefig(figures_dir / "fig4_ablation_topk.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--figures-dir", type=str, default="figures")
    args = parser.parse_args()

    _style()
    rdir = Path(args.results_dir)
    evals_dir = rdir / "evals" if (rdir / "evals").exists() else rdir
    fdir = Path(args.figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    plot_fig1(evals_dir, fdir)
    plot_table1(evals_dir, fdir)
    plot_fig3_fig4(evals_dir, fdir)
    print(f"Saved figures to {fdir}")


if __name__ == "__main__":
    main()
