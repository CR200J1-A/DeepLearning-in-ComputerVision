"""Run all 24 BN vs LN ablation experiments (2 norms x 4 batch sizes x 3 seeds)
on the formal 20-class CASIA-HWDB1.1 split (4,076 train / 717 val / 1,193 test).

Features:
- Identical initial conv & fc weights between BN and LN for each random seed.
- Mild training augmentation matching experiment1/code/train_cnn.py.
- Checkpoint resume support & GPU memory tracking.
- Supports --smoke for a 1-batch sanity check.
"""
import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

ABLATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ABLATION_DIR))
from models.basiccnn_bn import BasicCNNBN
from models.basiccnn_ln import BasicCNNLN

SPLIT_DIR = Path(r"D:\MyProgarm\DeepLearning in ComputerVision\experiment1\result\dataset")
CKPT_DIR = ABLATION_DIR / "checkpoints"
LOG_DIR = ABLATION_DIR / "logs"

EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 1e-4
MIN_LR = 1e-5
DROPOUT = 0.2
BATCH_SIZES = [8, 16, 32, 64]
NORMS = ["bn", "ln"]
SEEDS = [42, 43, 44]
IMAGE_SIZE = 64


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_images_to_memory(split_name: str, class_to_idx: dict[str, int] | None = None):
    d = SPLIT_DIR / split_name
    classes = sorted([p.name for p in d.iterdir() if p.is_dir()])
    if class_to_idx is None:
        class_to_idx = {c: i for i, c in enumerate(classes)}
    images, labels = [], []
    for c in classes:
        cls_dir = d / c
        idx = class_to_idx[c]
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                im = ImageOps.contain(Image.open(p).convert("L"), (IMAGE_SIZE, IMAGE_SIZE))
                canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 255)
                canvas.paste(im, ((IMAGE_SIZE - im.width) // 2, (IMAGE_SIZE - im.height) // 2))
                images.append(canvas)
                labels.append(idx)
    return images, labels, class_to_idx


class InMemoryCharDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.transform(self.images[idx]), self.labels[idx]


def build_transforms():
    # Match experiment1/code/train_cnn.py mild augmentation & normalization
    tf_train = transforms.Compose([
        transforms.RandomAffine(degrees=8.0, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=255),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    tf_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    return tf_train, tf_eval


def copy_shared_weights(src_bn: BasicCNNBN, dst_ln: BasicCNNLN) -> None:
    """Copy identical Conv2d & Linear initial weights from BN model to LN model."""
    src_sd = src_bn.state_dict()
    dst_sd = dst_ln.state_dict()
    for k, v in dst_sd.items():
        if k in src_sd and v.shape == src_sd[k].shape and ("BatchNorm" not in k):
            dst_sd[k] = src_sd[k].clone()
    dst_ln.load_state_dict(dst_sd)


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    correct = total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        bs = y.size(0)
        loss_sum += float(loss.item()) * bs
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += bs
    return loss_sum / max(total, 1), correct / max(total, 1)


def run_smoke(train_set, device):
    loader = DataLoader(train_set, batch_size=16, shuffle=True)
    x, y = next(iter(loader))
    x, y = x.to(device), y.to(device)
    crit = nn.CrossEntropyLoss()

    set_seed(42)
    bn = BasicCNNBN(20, DROPOUT).to(device)
    ln = BasicCNNLN(20, DROPOUT).to(device)
    copy_shared_weights(bn, ln)

    for name, m in [("BN", bn), ("LN", ln)]:
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        opt.zero_grad()
        logits = m(x)
        loss = crit(logits, y)
        loss.backward()
        opt.step()
        params = sum(p.numel() for p in m.parameters())
        print(f"[SMOKE {name}] logits={tuple(logits.shape)}, loss={loss.item():.4f}, params={params:,}")


def run_single(norm: str, bs: int, seed: int, init_sd_bn: dict, init_sd_ln: dict,
               train_set, val_set, test_set, device, epochs: int):
    tag = f"{norm}_bs{bs}_seed{seed}"
    log_csv = LOG_DIR / f"{tag}.csv"
    meta_json = LOG_DIR / f"{tag}_meta.json"
    best_ckpt = CKPT_DIR / f"{tag}_best.pt"
    last_ckpt = CKPT_DIR / f"{tag}_last.pt"

    if meta_json.is_file() and best_ckpt.is_file():
        print(f"[SKIP] {tag} already completed.")
        return

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    torch.cuda.reset_peak_memory_stats(device)

    model = (BasicCNNBN(20, DROPOUT) if norm == "bn" else BasicCNNLN(20, DROPOUT)).to(device)
    model.load_state_dict(copy.deepcopy(init_sd_bn if norm == "bn" else init_sd_ln))

    train_loader = DataLoader(train_set, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=MIN_LR)

    start_epoch = 1
    best_val_acc = -1.0
    best_epoch = 0
    history = []
    total_time = 0.0

    if last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        start_epoch = ck["epoch"] + 1
        best_val_acc = ck["best_val_acc"]
        best_epoch = ck["best_epoch"]
        history = ck["history"]
        total_time = ck["total_time"]

    pbar = tqdm(range(start_epoch, epochs + 1), desc=tag, leave=False)
    for ep in pbar:
        t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_correct = tr_total = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            b = y.size(0)
            tr_loss_sum += float(loss.item()) * b
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += b
        scheduler.step()
        tr_loss = tr_loss_sum / tr_total
        tr_acc = tr_correct / tr_total
        va_loss, va_acc = evaluate_loader(model, val_loader, criterion, device)
        ep_sec = time.perf_counter() - t0
        total_time += ep_sec

        row = {
            "epoch": ep,
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "train_loss": round(tr_loss, 6),
            "train_acc": round(tr_acc, 6),
            "val_loss": round(va_loss, 6),
            "val_acc": round(va_acc, 6),
            "epoch_sec": round(ep_sec, 4),
        }
        history.append(row)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = ep
            torch.save({"epoch": ep, "model_state": model.state_dict(), "val_acc": va_acc, "val_loss": va_loss}, best_ckpt)

        torch.save({
            "epoch": ep,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "history": history,
            "total_time": total_time,
        }, last_ckpt)
        pbar.set_postfix(val=f"{va_acc*100:.2f}%", best=f"{best_val_acc*100:.2f}%")

    peak_mem_mb = float(torch.cuda.max_memory_allocated(device)) / (1024 ** 2)

    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # Final evaluation on test set using best validation checkpoint ONLY
    best_sd = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_sd["model_state"])
    test_loss, test_acc = evaluate_loader(model, test_loader, criterion, device)

    # Measure epochs to reach >= 90% val accuracy as convergence speed indicator
    ep_to_90 = next((r["epoch"] for r in history if r["val_acc"] >= 0.90), None)
    ep_to_95 = next((r["epoch"] for r in history if r["val_acc"] >= 0.95), None)

    meta = {
        "tag": tag,
        "norm": norm,
        "batch_size": bs,
        "seed": seed,
        "epochs": epochs,
        "params": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 6),
        "best_val_loss": round(float(best_sd["val_loss"]), 6),
        "final_train_acc": history[-1]["train_acc"],
        "final_val_acc": history[-1]["val_acc"],
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "test_loss": round(test_loss, 6),
        "test_acc": round(test_acc, 6),
        "epoch_to_90_val": ep_to_90,
        "epoch_to_95_val": ep_to_95,
        "avg_epoch_sec": round(total_time / epochs, 4),
        "total_train_sec": round(total_time, 2),
        "peak_gpu_mem_mb": round(peak_mem_mb, 2),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] {tag:16s} | best_ep={best_epoch:2d} | val={best_val_acc*100:5.2f}% | test={test_acc*100:5.2f}% | {total_time:5.1f}s | mem={peak_mem_mb:.1f} MB")

    del model, optimizer, scheduler
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required on RTX 4060 GPU.")
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(0)}")

    tr_imgs, tr_lbls, c2i = load_images_to_memory("train")
    va_imgs, va_lbls, _ = load_images_to_memory("val", c2i)
    te_imgs, te_lbls, _ = load_images_to_memory("test", c2i)
    assert len(tr_lbls) == 4076 and len(va_lbls) == 717 and len(te_lbls) == 1193, \
        f"Unexpected counts: {len(tr_lbls)}, {len(va_lbls)}, {len(te_lbls)}"
    print(f"Loaded formal 20-class split: train={len(tr_lbls)}, val={len(va_lbls)}, test={len(te_lbls)}")

    tf_train, tf_eval = build_transforms()
    train_set = InMemoryCharDataset(tr_imgs, tr_lbls, tf_train)
    val_set = InMemoryCharDataset(va_imgs, va_lbls, tf_eval)
    test_set = InMemoryCharDataset(te_imgs, te_lbls, tf_eval)

    if args.smoke:
        run_smoke(train_set, device)
        return

    for seed in SEEDS:
        set_seed(seed)
        bn_init = BasicCNNBN(20, DROPOUT)
        ln_init = BasicCNNLN(20, DROPOUT)
        copy_shared_weights(bn_init, ln_init)
        sd_bn = copy.deepcopy(bn_init.state_dict())
        sd_ln = copy.deepcopy(ln_init.state_dict())

        for bs in BATCH_SIZES:
            for norm in NORMS:
                run_single(norm, bs, seed, sd_bn, sd_ln, train_set, val_set, test_set, device, args.epochs)

    print("All 24 experiments finished!")


if __name__ == "__main__":
    main()
