"""Generate all 6 academic English-labeled Matplotlib figures for BN vs LN ablation study."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ABLATION_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = ABLATION_DIR / "logs"
RES_DIR = ABLATION_DIR / "results"
FIG_DIR = ABLATION_DIR / "figures"

BATCH_SIZES = [8, 16, 32, 64]
SEEDS = [42, 43, 44]
BN_COLORS = {8: "#c0392b", 16: "#e67e22", 32: "#2980b9", 64: "#1b4f72"}
LN_COLORS = {8: "#a569bd", 16: "#16a085", 32: "#27ae60", 64: "#145a32"}

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def load_mean_curve(norm: str, bs: int, col: str):
    curves = []
    for seed in SEEDS:
        with open(LOG_DIR / f"{norm}_bs{bs}_seed{seed}.csv", "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            curves.append([float(r[col]) for r in reader])
    arr = np.array(curves)
    return arr.mean(axis=0), arr.std(axis=0)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))
    groups = summary["groups"]
    epochs = np.arange(1, 51)

    # Fig 1: Training Loss Comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
    for ax, norm, title, colors in [(axes[0], "bn", "BatchNorm2d — Train Loss", BN_COLORS),
                                     (axes[1], "ln", "LayerNorm2d — Train Loss", LN_COLORS)]:
        for bs in BATCH_SIZES:
            m, _ = load_mean_curve(norm, bs, "train_loss")
            ax.plot(epochs, m, color=colors[bs], linewidth=1.8, label=f"BS={bs}")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0].set_ylabel("Cross-Entropy Loss")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_train_loss.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Validation Loss Comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
    for ax, norm, title, colors in [(axes[0], "bn", "BatchNorm2d — Val Loss", BN_COLORS),
                                     (axes[1], "ln", "LayerNorm2d — Val Loss", LN_COLORS)]:
        for bs in BATCH_SIZES:
            m, _ = load_mean_curve(norm, bs, "val_loss")
            ax.plot(epochs, m, color=colors[bs], linewidth=1.8, label=f"BS={bs}")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0].set_ylabel("Cross-Entropy Loss")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_val_loss.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Validation Accuracy Comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
    for ax, norm, title, colors in [(axes[0], "bn", "BatchNorm2d — Val Accuracy", BN_COLORS),
                                     (axes[1], "ln", "LayerNorm2d — Val Accuracy", LN_COLORS)]:
        for bs in BATCH_SIZES:
            m, _ = load_mean_curve(norm, bs, "val_acc")
            ax.plot(epochs, m * 100.0, color=colors[bs], linewidth=1.8, label=f"BS={bs}")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Validation Accuracy (%)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_val_acc.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Batch Size vs Validation Accuracy (Mean ± Std)
    bn_g = [g for g in groups if g["norm"] == "BN"]
    ln_g = [g for g in groups if g["norm"] == "LN"]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    x = np.arange(len(BATCH_SIZES))
    ax.errorbar(x, [g["val_acc_mean"] for g in bn_g], yerr=[g["val_acc_std"] for g in bn_g],
                marker="o", capsize=5, linewidth=2.0, color="#2980b9", label="BatchNorm2d (Mean ± Std)")
    ax.errorbar(x, [g["val_acc_mean"] for g in ln_g], yerr=[g["val_acc_std"] for g in ln_g],
                marker="s", capsize=5, linewidth=2.0, color="#e67e22", label="LayerNorm2d (Mean ± Std)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in BATCH_SIZES])
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Best Validation Accuracy (%)")
    ax.set_title("Batch Size Sensitivity: BN vs LN (3 Seeds)")
    ax.grid(alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_bs_vs_acc.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Batch Size vs Training Time per Epoch
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    w = 0.34
    ax.bar(x - w / 2, [g["avg_epoch_sec_mean"] for g in bn_g], width=w, color="#6bb2e2", label="BatchNorm2d")
    ax.bar(x + w / 2, [g["avg_epoch_sec_mean"] for g in ln_g], width=w, color="#ee7d63", label="LayerNorm2d")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in BATCH_SIZES])
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Mean Training Time per Epoch (s)")
    ax.set_title("Batch Size vs Training Time per Epoch")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_bs_vs_time.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 6: BN vs LN Performance Summary (Test Acc, Best Epoch, Inference Latency)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    axes[0].bar(x - w / 2, [g["test_acc_mean"] for g in bn_g], yerr=[g["test_acc_std"] for g in bn_g],
                width=w, capsize=3, color="#6bb2e2", label="BN")
    axes[0].bar(x + w / 2, [g["test_acc_mean"] for g in ln_g], yerr=[g["test_acc_std"] for g in ln_g],
                width=w, capsize=3, color="#ee7d63", label="LN")
    axes[0].set_xticks(x); axes[0].set_xticklabels([str(b) for b in BATCH_SIZES])
    axes[0].set_xlabel("Batch Size"); axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_title("Test Accuracy (Mean ± Std)")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend()

    axes[1].bar(x - w / 2, [g["best_epoch_mean"] for g in bn_g], width=w, color="#6bb2e2", label="BN")
    axes[1].bar(x + w / 2, [g["best_epoch_mean"] for g in ln_g], width=w, color="#ee7d63", label="LN")
    axes[1].set_xticks(x); axes[1].set_xticklabels([str(b) for b in BATCH_SIZES])
    axes[1].set_xlabel("Batch Size"); axes[1].set_ylabel("Epoch")
    axes[1].set_title("Best Validation Epoch")
    axes[1].grid(axis="y", alpha=0.25); axes[1].legend()

    lat = summary["latency_bs1"]
    axes[2].bar(["BatchNorm2d", "LayerNorm2d"], [lat["bn"]["mean_ms"], lat["ln"]["mean_ms"]],
                width=0.5, color=["#6bb2e2", "#ee7d63"])
    axes[2].set_ylabel("Latency (ms / image)")
    axes[2].set_title("Inference Latency (BS=1)")
    axes[2].grid(axis="y", alpha=0.25)
    for idx, k in enumerate(["bn", "ln"]):
        v = lat[k]["mean_ms"]
        axes[2].text(idx, v + 0.02, f"{v:.3f} ms", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_summary.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated 6 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
