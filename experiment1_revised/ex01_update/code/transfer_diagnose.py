"""Fine-tune BasicCNN, SmallResNet, and DS-CNN on handwritten validation set (391 chars)
and evaluate strictly on handwritten test set (302 chars) + deterministic 10k CASIA subset
to quantify both domain adaptation gain and catastrophic forgetting.
"""
import copy
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from train_full import (
    DEFAULT_DATA,
    HAND,
    ROOT,
    BasicCNN,
    DSCNN,
    GntDataset,
    HandwrittenDataset,
    SmallResNet,
    cached_index,
    make_transform,
)

OUT_DIR = ROOT / "result/finetune"
FIG_CMP = ROOT / "report/figures/model_comparison.svg"

MODELS = [
    ("basic", "BasicCNN", BasicCNN, ROOT / "result/remote_20261212_2255/basic/result/basic/20261212_230023/basic/best.pt"),
    ("resnet", "SmallResNet", SmallResNet, ROOT / "result/remote_20261212_2255/resnet/result/resnet/20261212_230023/resnet/best.pt"),
    ("dscnn", "DS-CNN", DSCNN, ROOT / "result/remote_20261212_2255/dscnn/result/dscnn/20261212_230023/dscnn/best.pt"),
]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = top5_hit = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        top5 = logits.topk(5, dim=1).indices
        correct += int((top5[:, 0] == y).sum().item())
        top5_hit += int((top5 == y[:, None]).any(dim=1).sum().item())
        total += int(y.size(0))
    return {"samples": total, "correct": correct, "top1": correct / total, "top5": top5_hit / total}


def finetune(model, loader, device, mode: str, epochs: int = 15, lr: float = 1e-4):
    m = copy.deepcopy(model).to(device)
    if mode == "head_only":
        for name, p in m.named_parameters():
            p.requires_grad = name.startswith("classifier")
        # Keep BN running stats frozen during head-only adaptation
        m.eval()
        m.classifier.train()
    else:
        for p in m.parameters():
            p.requires_grad = True
        m.train()

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        if mode == "head_only":
            m.eval()
            m.classifier.train()
        else:
            m.train()
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = crit(m(x), y)
            loss.backward()
            opt.step()
    return m


def plot_three_model_comparison():
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    models = ["BasicCNN\n(793K)", "SmallResNet\n(1.20M)", "DS-CNN\n(624K)"]
    pub_top1 = [91.47, 94.62, 92.44]
    hand_top1 = [87.09, 88.41, 89.74]
    latency = [0.719, 1.799, 0.878]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    x = np.arange(len(models))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, pub_top1, width=w, color="#6bb2e2", label="Official Test Top-1")
    b2 = axes[0].bar(x + w / 2, hand_top1, width=w, color="#ee7d63", label="Handwritten Test Top-1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylim(82, 97.5)
    axes[0].set_ylabel("Top-1 Accuracy (%)")
    axes[0].set_title("Accuracy Comparison")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)

    b3 = axes[1].bar(x, latency, width=0.5, color="#8fcfb6")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models)
    axes[1].set_ylim(0, 2.2)
    axes[1].set_ylabel("Mean Latency (ms / char)")
    axes[1].set_title("Single-Char Inference Latency (RTX 4060)")
    axes[1].grid(axis="y", alpha=0.25)
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"{h:.3f} ms", ha="center", va="bottom", fontsize=8.8)

    plt.tight_layout()
    FIG_CMP.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_CMP, bbox_inches="tight")
    plt.close(fig)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf_train = make_transform(64, True)
    tf_eval = make_transform(64, False)

    # Load class mapping from BasicCNN checkpoint
    base_ckpt = torch.load(MODELS[0][3], map_location="cpu", weights_only=True)
    class_to_idx = base_ckpt["class_to_idx"]
    num_classes = len(class_to_idx)

    hw_val_ds = HandwrittenDataset(HAND / "validation/characters", class_to_idx, tf_train)
    hw_test_ds = HandwrittenDataset(HAND / "test/characters", class_to_idx, tf_eval)
    hw_val_loader = DataLoader(hw_val_ds, batch_size=64, shuffle=True, num_workers=0)
    hw_test_loader = DataLoader(hw_test_ds, batch_size=128, shuffle=False, num_workers=0)

    # Deterministic 10,000-sample subset of CASIA official test to measure forgetting
    test_paths = sorted((DEFAULT_DATA / "test").glob("*.gnt"))
    test_idx = cached_index(test_paths, ROOT / "dataset/index_full/test.npz")
    lookup = np.full(65536, -1, dtype=np.int32)
    for tag in np.unique(test_idx[4]):
        label = int(tag).to_bytes(2, "big").rstrip(b"\x00").decode("gb18030")
        if label in class_to_idx:
            lookup[int(tag)] = class_to_idx[label]
    all_test_ids = np.flatnonzero(lookup[test_idx[4]] >= 0)
    rng = np.random.default_rng(42)
    sub_ids = np.sort(rng.choice(all_test_ids, size=10000, replace=False))
    casia_sub_loader = DataLoader(GntDataset(test_paths, test_idx, sub_ids, lookup, tf_eval),
                                  batch_size=512, shuffle=False, num_workers=0)

    results = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "hand_val_samples": len(hw_val_ds), "hand_test_samples": len(hw_test_ds),
               "casia_subset_samples": len(sub_ids), "models": {}}

    for key, label, cls, ckpt_path in MODELS:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = cls(num_classes).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        zs_hw = evaluate(model, hw_test_loader, device)
        zs_ca = evaluate(model, casia_sub_loader, device)

        set_seed(42)
        m_head = finetune(model, hw_val_loader, device, mode="head_only", epochs=15, lr=5e-4)
        hd_hw = evaluate(m_head, hw_test_loader, device)
        hd_ca = evaluate(m_head, casia_sub_loader, device)

        set_seed(42)
        m_full = finetune(model, hw_val_loader, device, mode="full", epochs=15, lr=1e-4)
        fl_hw = evaluate(m_full, hw_test_loader, device)
        fl_ca = evaluate(m_full, casia_sub_loader, device)

        results["models"][key] = {
            "name": label,
            "base_epoch": int(ckpt["epoch"]),
            "zero_shot": {"hand_test": zs_hw, "casia_10k": zs_ca},
            "head_only_ft": {"hand_test": hd_hw, "casia_10k": hd_ca},
            "full_ft": {"hand_test": fl_hw, "casia_10k": fl_ca},
        }
        print(f"[{label}] ZS hand={zs_hw['top1']*100:.2f}% | HeadFT hand={hd_hw['top1']*100:.2f}% | FullFT hand={fl_hw['top1']*100:.2f}% | CASIA10k: {zs_ca['top1']*100:.2f}% -> {hd_ca['top1']*100:.2f}% / {fl_ca['top1']*100:.2f}%")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_three_model_comparison()
    print(f"Saved {OUT_DIR / 'summary.json'} and {FIG_CMP}")


if __name__ == "__main__":
    main()
