"""检验 BatchNorm 与 LayerNorm 对 Batch Size 的敏感性（固定 BasicCNN 主干）。"""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import torch
from torch import nn

import train_cnn

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = EXPERIMENT_DIR / "result" / "NORM_ABLATION"


def make_norm(norm_type: str, num_channels: int) -> nn.Module:
    if norm_type == "bn":
        return nn.BatchNorm2d(num_channels)
    if norm_type == "ln":
        # GroupNorm(1, C) 在 2D 特征图上对单样本的全部通道与空间像素归一化，等价于通道空间 LayerNorm
        return nn.GroupNorm(1, num_channels)
    raise ValueError(f"不支持的归一化类型：{norm_type}")


class NormConfigurableCNN(nn.Module):
    """与 BasicCNN 结构完全一致，但可切换 BatchNorm / LayerNorm 的对照模型。"""

    def __init__(self, num_classes=20, dropout=0.2, norm_type="bn"):
        super().__init__()
        self.norm_type = norm_type
        self.features = nn.Sequential(
            self._block(1, 32, norm_type),
            self._block(32, 64, norm_type),
            self._block(64, 128, norm_type),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _block(in_channels, out_channels, norm_type):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            make_norm(norm_type, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            make_norm(norm_type, out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def run_single_setting(norm_type: str, batch_size: int, epochs: int, out_dir: Path, device):
    tag = f"{norm_type}_bs{batch_size}"
    run_dir = out_dir / tag
    metrics_file = run_dir / "metrics.json"
    if metrics_file.is_file():
        print(f"[Skip] {tag} already completed.")
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    config = replace(train_cnn.ExperimentConfig(), batch_size=batch_size, epochs=epochs)
    train_cnn.seed_everything(config.seed)

    train_set, _ = train_cnn.load_split(train_cnn.SPLIT_DIR, "train", config)
    val_set, _ = train_cnn.load_split(train_cnn.SPLIT_DIR, "val", config, train_set.class_to_idx)
    test_set, _ = train_cnn.load_split(train_cnn.SPLIT_DIR, "test", config, train_set.class_to_idx)

    train_loader = train_cnn.make_loader(train_set, config, device, "train")
    val_loader = train_cnn.make_loader(val_set, config, device, "val")
    test_loader = train_cnn.make_loader(test_set, config, device, "test")

    model = NormConfigurableCNN(len(train_set.classes), config.dropout, norm_type=norm_type).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.min_lr)

    run_dir.mkdir(parents=True, exist_ok=True)
    best_state = None
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history = []

    train_cnn.synchronize(device)
    started = perf_counter()
    for epoch in range(1, config.epochs + 1):
        tr = train_cnn.run_epoch(model, train_loader, criterion, device, optimizer)
        va = train_cnn.run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        history.append({
            "epoch": epoch,
            "train_loss": tr["loss"],
            "val_loss": va["loss"],
            "train_accuracy": tr["accuracy"],
            "val_accuracy": va["accuracy"],
            "train_error": 1.0 - tr["accuracy"],
            "val_error": 1.0 - va["accuracy"],
        })
        if va["accuracy"] > best_val_acc or (va["accuracy"] == best_val_acc and va["loss"] < best_val_loss):
            best_val_acc = va["accuracy"]
            best_val_loss = va["loss"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 10, 20, 30, 40, config.epochs):
            print(
                f"  [{tag}] Epoch {epoch:02d}/{config.epochs} "
                f"loss={tr['loss']:.4f}/{va['loss']:.4f} acc={tr['accuracy']:.2%}/{va['accuracy']:.2%}",
                flush=True,
            )

    train_cnn.synchronize(device)
    wall_seconds = perf_counter() - started
    model.load_state_dict(best_state)
    te = train_cnn.run_epoch(model, test_loader, criterion, device)

    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    summary = {
        "tag": tag,
        "norm_type": norm_type,
        "batch_size": batch_size,
        "epochs": config.epochs,
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "best_val_loss": best_val_loss,
        "test_accuracy": te["accuracy"],
        "test_loss": te["loss"],
        "wall_seconds": wall_seconds,
        "sec_per_epoch": wall_seconds / config.epochs,
        "val_acc_std_last20": float(torch.tensor([h["val_accuracy"] for h in history[-20:]]).std().item()),
    }
    metrics_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Done] {tag}: best_epoch={best_epoch}, val_acc={best_val_acc:.2%}, "
        f"test_acc={te['accuracy']:.2%}, wall={wall_seconds:.1f}s"
    )
    return summary


def plot_ablation_results(results, out_dir: Path):
    font = train_cnn.chinese_tick_font(["归一化"])
    batch_sizes = sorted({r["batch_size"] for r in results})

    # 1. Validation error curves across batch sizes for BN vs LN
    fig, axes = plt.subplots(1, len(batch_sizes), figsize=(4.5 * len(batch_sizes), 3.8), sharey=True)
    if len(batch_sizes) == 1:
        axes = [axes]
    for ax, bs in zip(axes, batch_sizes):
        for norm_type, label, color in (("bn", "BatchNorm", "#1f77b4"), ("ln", "LayerNorm", "#d62728")):
            hist_path = out_dir / f"{norm_type}_bs{bs}" / "history.csv"
            if not hist_path.is_file():
                continue
            with hist_path.open("r", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            epochs = [int(r["epoch"]) for r in rows]
            val_err = [float(r["val_error"]) * 100 for r in rows]
            ax.plot(epochs, val_err, label=label, color=color, linewidth=1.6)
        ax.set_title(f"Batch Size = {bs}", fontproperties=font, fontsize=10.5)
        ax.set_xlabel("Epoch", fontsize=9.5)
        ax.set_ylim(0, 60)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5)
    axes[0].set_ylabel("Validation Error (%)", fontsize=9.5)
    fig.suptitle("BatchNorm vs LayerNorm 验证集错误率收敛曲线对比", fontproperties=font, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_dir / "norm_ablation_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Test accuracy bar/line vs batch size
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for norm_type, label, marker, color in (
        ("bn", "BatchNorm", "o", "#1f77b4"),
        ("ln", "LayerNorm", "s", "#d62728"),
    ):
        xs = [bs for bs in batch_sizes]
        ys = [next(r["test_accuracy"] * 100 for r in results if r["norm_type"] == norm_type and r["batch_size"] == bs) for bs in xs]
        ax.plot(range(len(xs)), ys, marker=marker, linewidth=2, markersize=7, label=label, color=color)
        for xi, yi in enumerate(ys):
            ax.text(xi, yi + 0.35, f"{yi:.2f}%", ha="center", fontsize=8.5, color=color)
    ax.set_xticks(range(len(batch_sizes)))
    ax.set_xticklabels([str(bs) for bs in batch_sizes])
    ax.set_xlabel("Batch Size", fontsize=10)
    ax.set_ylabel("Public Test Top-1 Accuracy (%)", fontsize=10)
    ax.set_title("归一化方法对 Batch Size 的敏感性对比", fontproperties=font, fontsize=11)
    ax.set_ylim(88, 99)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_dir / "norm_ablation_sensitivity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 32, 128])
    parser.add_argument("--norms", nargs="+", choices=("bn", "ln"), default=["bn", "ln"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = []
    for norm_type in args.norms:
        for bs in args.batch_sizes:
            res = run_single_setting(norm_type, bs, args.epochs, args.output_dir, device)
            results.append(res)

    (args.output_dir / "norm_ablation_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.output_dir / "norm_ablation_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = [
            "tag", "norm_type", "batch_size", "epochs", "parameters", "best_epoch",
            "best_val_accuracy", "test_accuracy", "test_loss", "wall_seconds", "sec_per_epoch", "val_acc_std_last20",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fields})

    plot_ablation_results(results, args.output_dir)
    print(f"All norm ablation results & plots saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

