import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from models import LSTMCaptioning, VanillaRNNCaptioning

BASE_DIR = Path(r"D:\MyProgarm\DeepLearning in ComputerVision\experiment2")
DATA_DIR = BASE_DIR / "result" / "data"
FEAT_DIR = BASE_DIR / "result" / "features"
CKPT_DIR = BASE_DIR / "result" / "checkpoints"
LOG_DIR = BASE_DIR / "result" / "logs"
FIG_DIR = BASE_DIR / "result" / "figures"

PAD_IDX = 0
UNK_IDX = 1
START_IDX = 2
END_IDX = 3


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CaptionFeatureDataset(Dataset):
    """Dataset pairing each caption with its cached image feature index."""

    def __init__(self, samples_path: Path, feat_path: Path, max_len: int = 30):
        with open(samples_path, "r", encoding="utf-8") as f:
            samples = json.load(f)

        feat_blob = torch.load(feat_path, map_location="cpu", weights_only=True)
        self.features = feat_blob["features"]  # (N, 2048) float16
        id_to_idx = feat_blob["id_to_idx"]
        self.max_len = max_len

        self.pairs = []
        for item in samples:
            img_idx = id_to_idx[item["image_id"]]
            for tok_ids in item["token_ids"]:
                self.pairs.append((img_idx, tok_ids))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_idx, tok_ids = self.pairs[idx]
        # Truncate content tokens to max_len - 1 so <START>+tokens and tokens+<END> fit max_len=30
        trimmed = tok_ids[: self.max_len - 1]
        cap_in = [START_IDX] + trimmed
        cap_tgt = trimmed + [END_IDX]
        return self.features[img_idx], torch.tensor(cap_in, dtype=torch.long), torch.tensor(cap_tgt, dtype=torch.long)


def collate_fn(batch):
    """Pad variable-length caption sequences to the batch max length."""
    feats, caps_in, caps_tgt = zip(*batch)
    feats_tensor = torch.stack(feats, dim=0)
    max_seq = max(len(c) for c in caps_in)
    bs = len(caps_in)

    padded_in = torch.full((bs, max_seq), PAD_IDX, dtype=torch.long)
    padded_tgt = torch.full((bs, max_seq), PAD_IDX, dtype=torch.long)
    for i, (cin, ctgt) in enumerate(zip(caps_in, caps_tgt)):
        n = len(cin)
        padded_in[i, :n] = cin
        padded_tgt[i, :n] = ctgt
    return feats_tensor, padded_in, padded_tgt


def build_model(model_type: str, vocab_size: int, device: torch.device) -> nn.Module:
    if model_type == "rnn":
        model = VanillaRNNCaptioning(vocab_size=vocab_size, embed_dim=256, hidden_dim=512, feat_dim=2048, pad_idx=PAD_IDX)
    elif model_type == "lstm":
        model = LSTMCaptioning(vocab_size=vocab_size, embed_dim=256, hidden_dim=512, feat_dim=2048, pad_idx=PAD_IDX)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    return model.to(device)


def run_epoch(model, loader, criterion, optimizer, device, grad_clip: float, train: bool):
    """Run one training or validation epoch and return (avg_loss, token_accuracy)."""
    model.train(train)
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for feats, cap_in, cap_tgt in loader:
            feats = feats.to(device, dtype=torch.float32, non_blocking=True)
            cap_in = cap_in.to(device, non_blocking=True)
            cap_tgt = cap_tgt.to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(feats, cap_in)  # (B, L, V)
            loss = criterion(logits.reshape(-1, logits.size(-1)), cap_tgt.reshape(-1))

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            mask = cap_tgt != PAD_IDX
            n_tokens = int(mask.sum().item())
            total_loss += float(loss.item()) * n_tokens
            preds = logits.argmax(dim=-1)
            total_correct += int(((preds == cap_tgt) & mask).sum().item())
            total_tokens += n_tokens

    avg_loss = total_loss / max(total_tokens, 1)
    acc = total_correct / max(total_tokens, 1)
    return avg_loss, acc


def plot_curves(history: list[dict], model_type: str, out_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    tr_loss = [row["train_loss"] for row in history]
    va_loss = [row["val_loss"] for row in history]
    tr_acc = [row["train_acc"] * 100.0 for row in history]
    va_acc = [row["val_acc"] * 100.0 for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    axes[0].plot(epochs, tr_loss, marker="o", markersize=3, label="Train Loss")
    axes[0].plot(epochs, va_loss, marker="s", markersize=3, label="Val Loss")
    axes[0].set_title(f"{model_type.upper()} Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, tr_acc, marker="o", markersize=3, label="Train Acc (%)")
    axes[1].plot(epochs, va_acc, marker="s", markersize=3, label="Val Acc (%)")
    axes[1].set_title(f"{model_type.upper()} Token Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_smoke_test(model_type: str, vocab_size: int, train_ds: Dataset, device: torch.device) -> None:
    """Verify 1 batch data loading, forward, loss, and backward pass."""
    loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
    feats, cap_in, cap_tgt = next(iter(loader))
    model = build_model(model_type, vocab_size, device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    feats = feats.to(device, dtype=torch.float32)
    cap_in = cap_in.to(device)
    cap_tgt = cap_tgt.to(device)

    optimizer.zero_grad()
    logits = model(feats, cap_in)
    loss = criterion(logits.reshape(-1, logits.size(-1)), cap_tgt.reshape(-1))
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()

    print(
        f"[SMOKE {model_type.upper()}] batch={feats.size(0)}, seq_len={cap_in.size(1)}, "
        f"logits={tuple(logits.shape)}, loss={loss.item():.4f}, grad_norm={float(grad_norm):.4f}"
    )


def train_model(args) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required on local RTX 4060 GPU; CUDA not available.")
    device = torch.device("cuda")
    set_seed(args.seed)

    with open(DATA_DIR / "vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    vocab_size = len(vocab["itos"])

    train_ds = CaptionFeatureDataset(DATA_DIR / "train_samples.json", FEAT_DIR / "train_features.pt", max_len=args.max_len)
    if args.smoke:
        run_smoke_test(args.model, vocab_size, train_ds, device)
        return

    val_ds = CaptionFeatureDataset(DATA_DIR / "val_samples.json", FEAT_DIR / "val_features.pt", max_len=args.max_len)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    last_ckpt = CKPT_DIR / f"{args.model}_last.pt"
    best_ckpt = CKPT_DIR / f"{args.model}_best.pt"
    log_csv = LOG_DIR / f"{args.model}_history.csv"
    log_json = LOG_DIR / f"{args.model}_summary.json"

    for bs in [args.batch_size, 64, 32]:
        if bs > args.batch_size:
            continue
        try:
            train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_fn)
            val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_fn)

            model = build_model(args.model, vocab_size, device)
            criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

            start_epoch = 1
            best_val_loss = float("inf")
            best_epoch = 0
            history = []

            if args.resume and last_ckpt.exists():
                ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model_state"])
                optimizer.load_state_dict(ckpt["optimizer_state"])
                start_epoch = ckpt["epoch"] + 1
                best_val_loss = ckpt["best_val_loss"]
                best_epoch = ckpt["best_epoch"]
                history = ckpt["history"]
                print(f"[{args.model.upper()}] Resuming from epoch {start_epoch} (best_val_loss={best_val_loss:.4f})")

            param_count = sum(p.numel() for p in model.parameters())
            print(f"[{args.model.upper()}] Device={torch.cuda.get_device_name(0)}, BatchSize={bs}, Params={param_count:,}, TrainPairs={len(train_ds):,}, ValPairs={len(val_ds):,}")

            for epoch in range(start_epoch, args.epochs + 1):
                t0 = time.perf_counter()
                tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, args.grad_clip, train=True)
                va_loss, va_acc = run_epoch(model, val_loader, criterion, optimizer, device, args.grad_clip, train=False)
                epoch_time = time.perf_counter() - t0

                row = {
                    "epoch": epoch,
                    "train_loss": round(tr_loss, 6),
                    "val_loss": round(va_loss, 6),
                    "train_acc": round(tr_acc, 6),
                    "val_acc": round(va_acc, 6),
                    "epoch_time_sec": round(epoch_time, 2),
                }
                history.append(row)

                if va_loss < best_val_loss:
                    best_val_loss = va_loss
                    best_epoch = epoch
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_type": args.model,
                            "vocab_size": vocab_size,
                            "model_state": model.state_dict(),
                            "val_loss": va_loss,
                            "val_acc": va_acc,
                            "batch_size": bs,
                        },
                        best_ckpt,
                    )

                torch.save(
                    {
                        "epoch": epoch,
                        "model_type": args.model,
                        "vocab_size": vocab_size,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "best_val_loss": best_val_loss,
                        "best_epoch": best_epoch,
                        "history": history,
                    },
                    last_ckpt,
                )

                with open(log_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                    writer.writeheader()
                    writer.writerows(history)

                print(
                    f"[{args.model.upper()}] Epoch {epoch:02d}/{args.epochs:02d} | "
                    f"train_loss={tr_loss:.4f}, val_loss={va_loss:.4f} | "
                    f"train_acc={tr_acc*100:.2f}%, val_acc={va_acc*100:.2f}% | "
                    f"time={epoch_time:.1f}s | best={best_epoch}"
                )

            plot_curves(history, args.model, FIG_DIR / f"{args.model}_curves.png")
            summary = {
                "model": args.model,
                "vocab_size": vocab_size,
                "param_count": param_count,
                "batch_size": bs,
                "epochs": args.epochs,
                "best_epoch": best_epoch,
                "best_val_loss": round(best_val_loss, 6),
                "avg_epoch_time_sec": round(sum(r["epoch_time_sec"] for r in history) / len(history), 2),
                "history": history,
            }
            with open(log_json, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"[{args.model.upper()}] Training finished. Best epoch={best_epoch}, best_val_loss={best_val_loss:.4f}")
            return
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[{args.model.upper()}] CUDA OOM at batch_size={bs}, trying smaller batch size...")
    raise RuntimeError("CUDA OOM even at batch_size=32")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["rnn", "lstm"], required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_len", type=int, default=30)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train_model(args)


if __name__ == "__main__":
    main()
