"""使用完整公开训练集（train + val 共 240 名书写者、4,793 张样本）训练全部模型并评估。"""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import train_cnn
from train_dscnn_v2 import DepthwiseSeparableCNNV2
from train_hog_mlp import HOGMLP, evaluate_hog_split, load_hog_dataset
from train_resnet2 import SmallResNetV2

EXPERIMENT_DIR = CODE_DIR.parent
HANDWRITTEN_DIR = EXPERIMENT_DIR / "dataset" / "handwritten"
DEFAULT_RESULT_DIR = EXPERIMENT_DIR / "result" / "FULL_TRAINING"
DEFAULT_MODEL_DIR = EXPERIMENT_DIR / "models" / "FULL_TRAINING"


def evaluate_cnn(model, loader, classes, device):
    res = train_cnn.run_epoch(model, loader, nn.CrossEntropyLoss(), device, collect_predictions=True)
    y_true, y_pred = res["targets"], res["predictions"]
    labels = list(range(len(classes)))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "samples": res["samples"],
        "correct": res["correct"],
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "loss": res["loss"],
        "cm": cm,
    }


def train_full_cnn(name, factory, config, device, result_root: Path, model_root: Path):
    train_cnn.seed_everything(config.seed)
    tr_part, _ = train_cnn.load_split(train_cnn.SPLIT_DIR, "train", config)
    va_part, _ = train_cnn.load_split(train_cnn.SPLIT_DIR, "val", config, tr_part.class_to_idx)
    classes = tr_part.classes
    full_train_set = ConcatDataset([tr_part, va_part])
    train_loader = train_cnn.make_loader(full_train_set, config, device, "train")

    casia_test_set, _ = train_cnn.load_split(train_cnn.SPLIT_DIR, "test", config, tr_part.class_to_idx)
    hw_val_set, _ = train_cnn.load_split(HANDWRITTEN_DIR, "val", config, tr_part.class_to_idx)
    hw_test_set, _ = train_cnn.load_split(HANDWRITTEN_DIR, "test", config, tr_part.class_to_idx)

    casia_test_loader = train_cnn.make_loader(casia_test_set, config, device, "test")
    hw_val_loader = train_cnn.make_loader(hw_val_set, config, device, "test")
    hw_test_loader = train_cnn.make_loader(hw_test_set, config, device, "test")

    model = factory(len(classes), config.dropout).to(device)
    params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.min_lr)

    run_res_dir = result_root / name
    run_mod_dir = model_root / name
    (run_res_dir / "figures").mkdir(parents=True, exist_ok=True)
    (run_res_dir / "metrics").mkdir(parents=True, exist_ok=True)
    run_mod_dir.mkdir(parents=True, exist_ok=True)

    train_cnn.synchronize(device)
    started = perf_counter()
    for epoch in range(1, config.epochs + 1):
        tr = train_cnn.run_epoch(model, train_loader, criterion, device, optimizer)
        scheduler.step()
        if epoch in (1, 10, 20, 30, 40, config.epochs):
            print(f"  [{name}] Epoch {epoch:02d}/{config.epochs} loss={tr['loss']:.4f} acc={tr['accuracy']:.2%}", flush=True)
    train_cnn.synchronize(device)
    wall = perf_counter() - started

    ckpt_path = run_mod_dir / f"{name}_full_epoch{config.epochs}.pth"
    train_cnn.save_checkpoint(ckpt_path, {
        "model": name,
        "epoch": config.epochs,
        "class_to_idx": tr_part.class_to_idx,
        "model_state_dict": model.state_dict(),
    })

    pub = evaluate_cnn(model, casia_test_loader, classes, device)
    hw_v = evaluate_cnn(model, hw_val_loader, classes, device)
    hw_t = evaluate_cnn(model, hw_test_loader, classes, device)
    lat = train_cnn.benchmark_inference(model, device, config)

    cm = pub["cm"]
    acc_cls = cm.diagonal() / cm.sum(axis=1)
    train_cnn.plot_test_results(classes, cm, acc_cls, run_res_dir / "figures", train_cnn.chinese_tick_font(classes))

    summary = {
        "model": name,
        "train_samples": len(full_train_set),
        "epochs": config.epochs,
        "parameters": params,
        "train_seconds": wall,
        "sec_per_epoch": wall / config.epochs,
        "single_char_mean_ms": lat["mean_ms"],
        "casia_test": {k: v for k, v in pub.items() if k != "cm"},
        "handwritten_val": {k: v for k, v in hw_v.items() if k != "cm"},
        "handwritten_test": {k: v for k, v in hw_t.items() if k != "cm"},
        "checkpoint": str(ckpt_path),
    }
    (run_res_dir / "metrics" / "full_train_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Done] {name}: casia_test={pub['accuracy']:.2%}, hw_val={hw_v['accuracy']:.2%}, "
        f"hw_test={hw_t['accuracy']:.2%}, wall={wall:.1f}s, lat={lat['mean_ms']:.3f}ms"
    )
    return summary


def train_full_hog(config, device, result_root: Path, model_root: Path):
    train_cnn.seed_everything(config.seed)
    classes = sorted(p.name for p in (train_cnn.SPLIT_DIR / "train").iterdir() if p.is_dir())
    x_tr1, y_tr1, t1 = load_hog_dataset(train_cnn.SPLIT_DIR / "train", classes)
    x_tr2, y_tr2, t2 = load_hog_dataset(train_cnn.SPLIT_DIR / "val", classes)
    x_tr = np.concatenate([x_tr1, x_tr2], axis=0)
    y_tr = np.concatenate([y_tr1, y_tr2], axis=0)

    x_te, y_te, _ = load_hog_dataset(train_cnn.SPLIT_DIR / "test", classes)
    x_hw_v, y_hw_v, _ = load_hog_dataset(HANDWRITTEN_DIR / "val", classes)
    x_hw_t, y_hw_t, _ = load_hog_dataset(HANDWRITTEN_DIR / "test", classes)

    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=config.batch_size, shuffle=True)
    model = HOGMLP(in_dim=x_tr.shape[1], num_classes=len(classes)).to(device)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.min_lr)
    criterion = nn.CrossEntropyLoss()

    started = perf_counter()
    for _ in range(config.epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
    wall = perf_counter() - started

    run_res_dir = result_root / "HOG_MLP"
    run_mod_dir = model_root / "HOG_MLP"
    (run_res_dir / "metrics").mkdir(parents=True, exist_ok=True)
    run_mod_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_mod_dir / f"HOG_MLP_full_epoch{config.epochs}.pth"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    pub = evaluate_hog_split(model, x_te, y_te, classes, device)
    hw_v = evaluate_hog_split(model, x_hw_v, y_hw_v, classes, device)
    hw_t = evaluate_hog_split(model, x_hw_t, y_hw_t, classes, device)
    summary = {
        "model": "HOG+MLP",
        "train_samples": len(x_tr),
        "epochs": config.epochs,
        "parameters": params,
        "train_seconds": wall,
        "sec_per_epoch": wall / config.epochs,
        "single_char_mean_ms": None,
        "casia_test": {k: v for k, v in pub.items() if k != "cm"},
        "handwritten_val": {k: v for k, v in hw_v.items() if k != "cm"},
        "handwritten_test": {k: v for k, v in hw_t.items() if k != "cm"},
        "checkpoint": str(ckpt_path),
    }
    (run_res_dir / "metrics" / "full_train_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] HOG+MLP: casia_test={pub['accuracy']:.2%}, hw_val={hw_v['accuracy']:.2%}, hw_test={hw_t['accuracy']:.2%}, wall={wall:.1f}s")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()

    config = train_cnn.ExperimentConfig(epochs=args.epochs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("BasicCNN", lambda n, d: train_cnn.BasicCNN(n, d)),
        ("SmallResNetV2", lambda n, d: SmallResNetV2(n, d)),
        ("DS-CNN", lambda n, d: DepthwiseSeparableCNNV2(n, d)),
    ]

    all_summaries = []
    for name, factory in specs:
        print(f"=== Full Training: {name} ===")
        all_summaries.append(train_full_cnn(name, factory, config, device, args.result_dir, args.model_dir))

    print("=== Full Training: HOG+MLP ===")
    all_summaries.append(train_full_hog(config, device, args.result_dir, args.model_dir))

    args.result_dir.mkdir(parents=True, exist_ok=True)
    (args.result_dir / "full_training_summary.json").write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.result_dir / "full_training_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model", "train_samples", "parameters", "train_seconds",
            "casia_test_acc", "casia_test_f1", "hw_val_acc", "hw_test_acc", "single_char_mean_ms",
        ])
        for s in all_summaries:
            writer.writerow([
                s["model"], s["train_samples"], s["parameters"], f"{s['train_seconds']:.2f}",
                f"{s['casia_test']['accuracy']:.4f}", f"{s['casia_test']['macro_f1']:.4f}",
                f"{s['handwritten_val']['accuracy']:.4f}", f"{s['handwritten_test']['accuracy']:.4f}",
                f"{s['single_char_mean_ms']:.3f}" if s["single_char_mean_ms"] is not None else "N/A",
            ])
    print(f"All full-training results saved to {args.result_dir}")


if __name__ == "__main__":
    main()
