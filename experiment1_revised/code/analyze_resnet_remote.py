"""Analyze remote SmallResNet (epoch 21), measure local RTX 4060 latency, and plot history SVG."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from train_full import (
    DEFAULT_DATA,
    HAND,
    ROOT,
    GntDataset,
    HandwrittenDataset,
    SmallResNet,
    cached_index,
    make_transform,
)

RUN_DIR = ROOT / "result/remote_20261212_2255/resnet/result/resnet/20261212_230023"
CKPT_PATH = RUN_DIR / "resnet/best.pt"
HIST_PATH = RUN_DIR / "resnet/history.json"
OUT_DIR = ROOT / "result/resnet_remote_analysis"
FIG_PATH = ROOT / "report/figures/resnet_history.svg"


def bench_gpu(model, device, warmup=100, runs=1000):
    x = torch.randn(1, 1, 64, 64, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        times = np.empty(runs, dtype=np.float64)
        for i in range(runs):
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            times[i] = (time.perf_counter() - t0) * 1000.0
    return {
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }


@torch.no_grad()
def eval_loader(model, loader, device, num_classes):
    model.eval()
    all_labels = []
    all_top5 = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        top5 = logits.topk(5, dim=1).indices.cpu().numpy()
        all_labels.append(y.numpy())
        all_top5.append(top5)
    y = np.concatenate(all_labels)
    p = np.concatenate(all_top5)
    top1 = p[:, 0] == y
    top5 = (p == y[:, None]).any(axis=1)
    rank2 = int((~top1 & (p[:, 1] == y)).sum())

    # Macro precision/recall/F1
    tp = np.bincount(y[top1], minlength=num_classes).astype(np.float64)
    fp = np.bincount(p[~top1, 0], minlength=num_classes).astype(np.float64)
    fn = np.bincount(y[~top1], minlength=num_classes).astype(np.float64)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    present = np.bincount(y, minlength=num_classes) > 0

    return {
        "samples": int(len(y)),
        "correct": int(top1.sum()),
        "top1": float(top1.mean()),
        "top5": float(top5.mean()),
        "rank2_among_errors": rank2,
        "macro_precision": float(prec[present].mean()),
        "macro_recall": float(rec[present].mean()),
        "macro_f1": float(f1[present].mean()),
    }, y, p


def plot_history(history, best_epoch, out_path):
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train"]["loss"] for h in history]
    ov_loss = [h["official_val"]["loss"] for h in history]
    hv_loss = [h["handwritten_val"]["loss"] for h in history]
    tr_acc = [h["train"]["accuracy"] * 100 for h in history]
    ov_acc = [h["official_val"]["accuracy"] * 100 for h in history]
    hv_acc = [h["handwritten_val"]["accuracy"] * 100 for h in history]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    axes[0].plot(epochs, tr_loss, label="Train")
    axes[0].plot(epochs, ov_loss, label="Official Val")
    axes[0].plot(epochs, hv_loss, label="Handwritten Val")
    axes[0].axvline(best_epoch, color="#666666", linestyle="--", linewidth=1, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, tr_acc, label="Train")
    axes[1].plot(epochs, ov_acc, label="Official Val")
    axes[1].plot(epochs, hv_acc, label="Handwritten Val")
    axes[1].axvline(best_epoch, color="#666666", linestyle="--", linewidth=1, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Top-1 Accuracy (%)")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(class_to_idx)

    model = SmallResNet(num_classes).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    module_params = {name: sum(p.numel() for p in mod.parameters()) for name, mod in model.named_children()}

    history = json.loads(HIST_PATH.read_text(encoding="utf-8"))
    best_epoch = int(ckpt["epoch"])
    plot_history(history, best_epoch, FIG_PATH)

    tfm = make_transform(64, False)
    test_paths = sorted((DEFAULT_DATA / "test").glob("*.gnt"))
    test_idx = cached_index(test_paths, ROOT / "dataset/index_full/test.npz")
    lookup = np.full(65536, -1, dtype=np.int32)
    for tag in np.unique(test_idx[4]):
        label = int(tag).to_bytes(2, "big").rstrip(b"\x00").decode("gb18030")
        if label in class_to_idx:
            lookup[int(tag)] = class_to_idx[label]
    test_ids = np.flatnonzero(lookup[test_idx[4]] >= 0)
    official_ds = GntDataset(test_paths, test_idx, test_ids, lookup, tfm)
    hand_ds = HandwrittenDataset(HAND / "test/characters", class_to_idx, tfm)

    off_loader = DataLoader(official_ds, batch_size=512, shuffle=False, num_workers=0, pin_memory=True)
    hand_loader = DataLoader(hand_ds, batch_size=128, shuffle=False, num_workers=0)

    off_metrics, off_y, off_p = eval_loader(model, off_loader, device, num_classes)
    hand_metrics, hand_y, hand_p = eval_loader(model, hand_loader, device, num_classes)

    latency = bench_gpu(model, device)

    # Specific confusion checks: 未->末, 睛->晴
    def conf_count(t_ch, p_ch):
        ti = class_to_idx[t_ch]
        pi = class_to_idx[p_ch]
        mask = off_y == ti
        return int((off_p[mask, 0] == pi).sum()), int(mask.sum())

    # Top-6 handwritten errors
    hand_errs = []
    for i in np.flatnonzero(hand_p[:, 0] != hand_y):
        p_path = hand_ds.samples[i][0]
        hand_errs.append({
            "true": idx_to_class[int(hand_y[i])],
            "pred1": idx_to_class[int(hand_p[i, 0])],
            "pred2": idx_to_class[int(hand_p[i, 1])],
            "file": p_path.name,
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / "resnet_test.npz", labels=off_y, predictions=off_p)
    np.savez_compressed(OUT_DIR / "resnet_hand_test.npz", labels=hand_y, predictions=hand_p)

    h1, hbest, h50 = history[0], history[best_epoch - 1], history[-1]
    out = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "best_epoch": best_epoch,
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "module_params": module_params,
        "history_key_epochs": {
            "epoch1": {"train_loss": h1["train"]["loss"], "train_acc": h1["train"]["accuracy"]},
            "best": {
                "epoch": best_epoch,
                "official_val_acc": hbest["official_val"]["accuracy"],
                "hand_val_acc": hbest["handwritten_val"]["accuracy"],
                "hand_val_correct": hbest["handwritten_val"]["correct"],
                "selection_score": hbest["selection_score"],
            },
            "epoch50": {
                "train_loss": h50["train"]["loss"],
                "train_acc": h50["train"]["accuracy"],
                "official_val_acc": h50["official_val"]["accuracy"],
                "hand_val_acc": h50["handwritten_val"]["accuracy"],
            },
        },
        "latency": latency,
        "official_test": off_metrics,
        "handwritten_test": hand_metrics,
        "specific_confusions": {
            "wei_to_mo": conf_count("未", "末"),
            "jing_to_qing": conf_count("睛", "晴"),
        },
        "hand_errors_sample": hand_errs[:12],
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
