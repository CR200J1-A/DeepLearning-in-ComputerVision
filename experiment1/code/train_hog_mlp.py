"""纯手工 NumPy 提取 HOG 特征 + 多层全连接网络（MLP）手写汉字分类（选做加分项 b）。"""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import train_cnn

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
HANDWRITTEN_DIR = EXPERIMENT_DIR / "dataset" / "handwritten"
DEFAULT_OUT_DIR = EXPERIMENT_DIR / "result" / "HOG_MLP"


def extract_hog(gray_64: np.ndarray, cell_size: int = 8, block_size: int = 2, n_bins: int = 9) -> np.ndarray:
    """纯手工 NumPy 实现的 HOG 特征提取（无第三方视觉库依赖）。"""
    img = gray_64.astype(np.float32) / 255.0
    # 1. 中心差分计算梯度幅值与无向梯度角 [0, 180)
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gy[1:-1, :] = img[2:, :] - img[:-2, :]
    gx[:, 0] = img[:, 1] - img[:, 0]
    gx[:, -1] = img[:, -1] - img[:, -2]
    gy[0, :] = img[1, :] - img[0, :]
    gy[-1, :] = img[-1, :] - img[-2, :]

    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0

    # 2. 按 cell_size×cell_size 划分网格并按角度线性插值投票到 9 个方向 bin
    h, w = img.shape
    cy, cx = h // cell_size, w // cell_size
    bin_width = 180.0 / n_bins
    bin_pos = ang / bin_width
    b0 = np.floor(bin_pos).astype(np.int32) % n_bins
    b1 = (b0 + 1) % n_bins
    w1 = bin_pos - np.floor(bin_pos)
    w0 = 1.0 - w1

    hist = np.zeros((cy, cx, n_bins), dtype=np.float32)
    cell_mag = mag.reshape(cy, cell_size, cx, cell_size).transpose(0, 2, 1, 3)
    cell_b0 = b0.reshape(cy, cell_size, cx, cell_size).transpose(0, 2, 1, 3)
    cell_b1 = b1.reshape(cy, cell_size, cx, cell_size).transpose(0, 2, 1, 3)
    cell_w0 = w0.reshape(cy, cell_size, cx, cell_size).transpose(0, 2, 1, 3)
    cell_w1 = w1.reshape(cy, cell_size, cx, cell_size).transpose(0, 2, 1, 3)

    for b in range(n_bins):
        hist[:, :, b] += ((cell_b0 == b) * cell_mag * cell_w0).sum(axis=(2, 3))
        hist[:, :, b] += ((cell_b1 == b) * cell_mag * cell_w1).sum(axis=(2, 3))

    # 3. 2×2 cell 组成重叠 Block 并做 L2-Hys 归一化
    by, bx = cy - block_size + 1, cx - block_size + 1
    blocks = []
    eps = 1e-5
    for y in range(by):
        for x in range(bx):
            vec = hist[y : y + block_size, x : x + block_size, :].ravel()
            vec = vec / np.sqrt(np.sum(vec * vec) + eps * eps)
            vec = np.minimum(vec, 0.2)
            vec = vec / np.sqrt(np.sum(vec * vec) + eps * eps)
            blocks.append(vec)
    return np.concatenate(blocks, axis=0)


class HOGMLP(nn.Module):
    """多层全连接神经网络 + Softmax 分类器（输入 1,764 维 HOG 特征）。"""

    def __init__(self, in_dim: int = 1764, num_classes: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def load_hog_dataset(split_dir: Path, classes, size: int = 64):
    lb = train_cnn.Letterbox(size)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    feats, labels = [], []
    t0 = perf_counter()
    for cls_name in classes:
        for p in sorted((split_dir / cls_name).glob("*.png")):
            img = lb(Image.open(p).convert("L"))
            feats.append(extract_hog(np.asarray(img)))
            labels.append(class_to_idx[cls_name])
    elapsed = perf_counter() - t0
    return np.stack(feats), np.array(labels, dtype=np.int64), elapsed


def evaluate_hog_split(model, x_np, y_np, classes, device):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x_np).to(device))
        loss = float(nn.CrossEntropyLoss()(logits, torch.from_numpy(y_np).to(device)).item())
        preds = logits.argmax(dim=1).cpu().numpy()
    acc = float(accuracy_score(y_np, preds))
    p, r, f1, _ = precision_recall_fscore_support(y_np, preds, labels=list(range(len(classes))), average="macro", zero_division=0)
    cm = confusion_matrix(y_np, preds, labels=list(range(len(classes))))
    return {"samples": len(y_np), "correct": int((preds == y_np).sum()), "accuracy": acc, "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f1), "loss": loss, "cm": cm}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.output_dir / "figures"
    metrics_dir = args.output_dir / "metrics"
    figures_dir.mkdir(exist_ok=True)
    metrics_dir.mkdir(exist_ok=True)

    train_cnn.seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = sorted(p.name for p in (train_cnn.SPLIT_DIR / "train").iterdir() if p.is_dir())

    print("Extracting HOG features...")
    x_tr, y_tr, t_tr = load_hog_dataset(train_cnn.SPLIT_DIR / "train", classes)
    x_va, y_va, t_va = load_hog_dataset(train_cnn.SPLIT_DIR / "val", classes)
    x_te, y_te, t_te = load_hog_dataset(train_cnn.SPLIT_DIR / "test", classes)
    x_hw_val, y_hw_val, _ = load_hog_dataset(HANDWRITTEN_DIR / "val", classes)
    x_hw_test, y_hw_test, _ = load_hog_dataset(HANDWRITTEN_DIR / "test", classes)
    print(f"HOG dim={x_tr.shape[1]}, train={len(x_tr)} ({t_tr:.2f}s), val={len(x_va)}, test={len(x_te)}")

    train_loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=args.batch_size, shuffle=True)
    model = HOGMLP(in_dim=x_tr.shape[1], num_classes=len(classes)).to(device)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()

    history = []
    best_val_acc = -1.0
    best_epoch = 0
    best_state = None
    t_train_start = perf_counter()

    for epoch in range(1, args.epochs + 1):
        t_ep = perf_counter()
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(yb)
            tr_correct += int((out.argmax(dim=1) == yb).sum().item())
            tr_total += len(yb)
        scheduler.step()
        ep_time = perf_counter() - t_ep

        va_res = evaluate_hog_split(model, x_va, y_va, classes, device)
        history.append({
            "epoch": epoch,
            "train_loss": tr_loss / tr_total,
            "val_loss": va_res["loss"],
            "train_accuracy": tr_correct / tr_total,
            "val_accuracy": va_res["accuracy"],
            "train_error": 1.0 - tr_correct / tr_total,
            "val_error": 1.0 - va_res["accuracy"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_training_time_seconds": ep_time,
        })
        if va_res["accuracy"] > best_val_acc:
            best_val_acc = va_res["accuracy"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_wall = perf_counter() - t_train_start
    model.load_state_dict(best_state)
    train_cnn.plot_history(history, figures_dir)

    pub_test = evaluate_hog_split(model, x_te, y_te, classes, device)
    hw_val = evaluate_hog_split(model, x_hw_val, y_hw_val, classes, device)
    hw_test = evaluate_hog_split(model, x_hw_test, y_hw_test, classes, device)

    # 测量单字端到端推理耗时：HOG CPU 提取 + MLP GPU 前向
    sample_gray = np.asarray(train_cnn.Letterbox(64)(Image.open(sorted((train_cnn.SPLIT_DIR / "test" / classes[0]).glob("*.png"))[0]).convert("L")))
    t_hog = []
    t_mlp = []
    model.eval()
    with torch.no_grad():
        for _ in range(30):
            _ = model(torch.from_numpy(extract_hog(sample_gray)[None, :]).to(device))
        for _ in range(200):
            s0 = perf_counter()
            feat = extract_hog(sample_gray)
            s1 = perf_counter()
            t_hog.append((s1 - s0) * 1000.0)
            xt = torch.from_numpy(feat[None, :]).to(device)
            train_cnn.synchronize(device)
            s2 = perf_counter()
            _ = model(xt)
            train_cnn.synchronize(device)
            t_mlp.append((perf_counter() - s2) * 1000.0)

    cm = pub_test["cm"]
    support = cm.sum(axis=1)
    accuracies = cm.diagonal() / support
    train_cnn.plot_test_results(classes, cm, accuracies, figures_dir, train_cnn.chinese_tick_font(classes))

    pairs = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            f, r = int(cm[i, j]), int(cm[j, i])
            if f + r:
                pairs.append((classes[i], classes[j], f, r, f + r))
    pairs.sort(key=lambda row: (-row[-1], row[0], row[1]))
    train_cnn.write_csv(metrics_dir / "error_pairs.csv", ("char_a", "char_b", "a_predicted_as_b", "b_predicted_as_a", "total"), pairs)
    train_cnn.write_csv(metrics_dir / "per_class_accuracy.csv", ("character", "samples", "correct", "accuracy"), zip(classes, support, cm.diagonal(), accuracies))

    summary = {
        "model": "HOG+MLP",
        "hog_dim": int(x_tr.shape[1]),
        "parameters": params,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "train_epochs_seconds": train_wall,
        "hog_extract_train_seconds": t_tr,
        "casia_test": {k: v for k, v in pub_test.items() if k != "cm"},
        "handwritten_val": {k: v for k, v in hw_val.items() if k != "cm"},
        "handwritten_test": {k: v for k, v in hw_test.items() if k != "cm"},
        "single_char_ms": {
            "hog_mean_ms": float(np.mean(t_hog)),
            "mlp_mean_ms": float(np.mean(t_mlp)),
            "total_mean_ms": float(np.mean(t_hog) + np.mean(t_mlp)),
        },
        "top_error_pairs": pairs[:8],
    }
    (metrics_dir / "hog_mlp_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"HOG+MLP: params={params}, best_epoch={best_epoch} (val={best_val_acc:.2%}), casia_test={pub_test['accuracy']:.2%}, hw_val={hw_val['accuracy']:.2%}, hw_test={hw_test['accuracy']:.2%}")
    print(f"Single char: HOG={summary['single_char_ms']['hog_mean_ms']:.3f}ms + MLP={summary['single_char_ms']['mlp_mean_ms']:.3f}ms = {summary['single_char_ms']['total_mean_ms']:.3f}ms")
    print("Top error pairs:", pairs[:5])


if __name__ == "__main__":
    main()
