"""Train Vanilla RNN or LSTM image captioning decoder on cached ResNet50 features.

Supports:
- Preloading sharded ResNet50 features into a compact FP16 CPU tensor (~464 MB for train)
  for zero disk I/O thrashing during shuffled training.
- Teacher Forcing with CrossEntropyLoss(ignore_index=PAD_IDX).
- Gradient clipping (5.0), Adam(lr=1e-3), AMP mixed precision on RTX 4060.
- Full checkpoint resume (--resume) and 1-batch smoke test (--smoke).
"""
import argparse
import csv
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from models import build_model

BASE = Path(r"D:\MyProgarm\DeepLearning in ComputerVision\experiment2")
DATA_DIR = BASE / "result/data"
FEAT_DIR = BASE / "result/features/resnet50"
CKPT_DIR = BASE / "result/checkpoints"
LOG_DIR = BASE / "result/logs"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split_features_fp16(split: str):
    """Load all shards of a split into one contiguous FP16 CPU tensor + id->row map."""
    split_dir = FEAT_DIR / split
    shard_paths = sorted(split_dir.glob("features_*.pt"))
    if not shard_paths:
        raise FileNotFoundError(f"No feature shards in {split_dir}")

    all_ids = []
    chunks = []
    for sp in shard_paths:
        obj = torch.load(sp, map_location="cpu", weights_only=True)
        all_ids.extend(int(i) for i in obj["image_ids"])
        chunks.append(obj["features"].to(torch.float16))
    feat_mat = torch.cat(chunks, dim=0).contiguous()
    id_to_row = {img_id: row for row, img_id in enumerate(all_ids)}
    return feat_mat, id_to_row


def build_caption_tensors(split: str, id_to_row: dict):
    pack = torch.load(DATA_DIR / f"{split}_captions.pt", map_location="cpu", weights_only=True)
    img_ids = pack["image_ids"].tolist()
    feat_rows = torch.tensor([id_to_row[i] for i in img_ids], dtype=torch.int64)
    seqs = pack["sequences"].to(torch.int64)
    return feat_rows, seqs


def run_epoch(
    model,
    feat_mat,
    feat_rows,
    seqs,
    batch_size: int,
    criterion,
    device: torch.device,
    optimizer=None,
    scaler=None,
    grad_clip: float = 5.0,
    pad_idx: int = 0,
    smoke: bool = False,
):
    is_train = optimizer is not None
    model.train(is_train)

    n_samples = seqs.size(0)
    if is_train:
        perm = torch.randperm(n_samples)
    else:
        perm = torch.arange(n_samples)

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    use_amp = device.type == "cuda"

    for start in range(0, n_samples, batch_size):
        idx = perm[start : start + batch_size]
        rows = feat_rows[idx]
        batch_feats = feat_mat[rows].to(device=device, dtype=torch.float32, non_blocking=True)
        batch_seqs = seqs[idx].to(device=device, non_blocking=True)

        inp = batch_seqs[:, :-1]
        tgt = batch_seqs[:, 1:]

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(batch_feats, inp)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
        else:
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(batch_feats, inp)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))

        with torch.no_grad():
            mask = tgt != pad_idx
            n_tok = int(mask.sum().item())
            preds = logits.argmax(dim=-1)
            n_cor = int(((preds == tgt) & mask).sum().item())
            total_loss += float(loss.item()) * n_tok
            total_correct += n_cor
            total_tokens += n_tok

        if smoke:
            break

    avg_loss = total_loss / max(1, total_tokens)
    avg_acc = total_correct / max(1, total_tokens)
    return avg_loss, avg_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["rnn", "lstm"], required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available! Aborting instead of running on CPU.")
    device = torch.device("cuda")
    set_seed(args.seed)

    vocab = json.loads((DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
    vocab_size = vocab["vocab_size"]
    pad_idx = vocab["pad_idx"]

    print(f"[{args.model.upper()}] Loading cached ResNet50 features into RAM (FP16)...")
    t0 = time.perf_counter()
    tr_feats, tr_id2row = load_split_features_fp16("train")
    va_feats, va_id2row = load_split_features_fp16("val")
    tr_rows, tr_seqs = build_caption_tensors("train", tr_id2row)
    va_rows, va_seqs = build_caption_tensors("val", va_id2row)
    print(
        f"[{args.model.upper()}] Loaded train={tr_feats.shape} ({tr_seqs.size(0)} caps), "
        f"val={va_feats.shape} ({va_seqs.size(0)} caps) in {time.perf_counter() - t0:.2f}s"
    )

    model = build_model(
        args.model,
        vocab_size=vocab_size,
        feat_dim=2048,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        pad_idx=pad_idx,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[{args.model.upper()}] Parameters: {param_count:,} | Device: {torch.cuda.get_device_name(0)}")

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda")

    if args.smoke:
        tr_loss, tr_acc = run_epoch(
            model, tr_feats, tr_rows, tr_seqs, args.batch_size, criterion, device,
            optimizer=optimizer, scaler=scaler, grad_clip=args.grad_clip, pad_idx=pad_idx, smoke=True
        )
        va_loss, va_acc = run_epoch(
            model, va_feats, va_rows, va_seqs, args.batch_size, criterion, device,
            optimizer=None, pad_idx=pad_idx, smoke=True
        )
        sample_out = model.greedy_decode(va_feats[:2].to(device=device, dtype=torch.float32))
        print(
            f"[SMOKE {args.model.upper()}] OK | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} | decoded_lens={[len(x) for x in sample_out]}"
        )
        return

    last_ckpt = CKPT_DIR / f"{args.model}_last.pt"
    best_ckpt = CKPT_DIR / f"{args.model}_best.pt"
    hist_csv = LOG_DIR / f"{args.model}_history.csv"
    summary_json = LOG_DIR / f"{args.model}_summary.json"

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    history = []

    if args.resume and last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        if "scaler_state" in state:
            scaler.load_state_dict(state["scaler_state"])
        start_epoch = state["epoch"] + 1
        best_val_loss = state["best_val_loss"]
        best_epoch = state["best_epoch"]
        history = state["history"]
        print(f"[{args.model.upper()}] Resumed from epoch {state['epoch']} (best_val_loss={best_val_loss:.4f} @ ep {best_epoch})")

    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.perf_counter()
        tr_loss, tr_acc = run_epoch(
            model, tr_feats, tr_rows, tr_seqs, args.batch_size, criterion, device,
            optimizer=optimizer, scaler=scaler, grad_clip=args.grad_clip, pad_idx=pad_idx, smoke=False
        )
        va_loss, va_acc = run_epoch(
            model, va_feats, va_rows, va_seqs, args.batch_size, criterion, device,
            optimizer=None, pad_idx=pad_idx, smoke=False
        )
        ep_time = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            "val_loss": round(va_loss, 6),
            "train_acc": round(tr_acc, 6),
            "val_acc": round(va_acc, 6),
            "epoch_time_sec": round(ep_time, 3),
        }
        history.append(row)
        print(
            f"[{args.model.upper()}] Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc*100:.2f}% | "
            f"val_loss={va_loss:.4f} val_acc={va_acc*100:.2f}% | time={ep_time:.2f}s",
            flush=True,
        )

        is_best = va_loss < best_val_loss
        if is_best:
            best_val_loss = va_loss
            best_epoch = epoch

        ckpt_payload = {
            "model_type": args.model,
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "vocab_size": vocab_size,
            "feat_dim": 2048,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "pad_idx": pad_idx,
            "param_count": param_count,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "history": history,
        }
        torch.save(ckpt_payload, last_ckpt)
        if is_best:
            torch.save(ckpt_payload, best_ckpt)

        with hist_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "epoch_time_sec"],
            )
            writer.writeheader()
            writer.writerows(history)

    avg_epoch_time = sum(r["epoch_time_sec"] for r in history) / max(1, len(history))
    summary = {
        "model_type": args.model,
        "param_count": param_count,
        "vocab_size": vocab_size,
        "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "epochs": args.epochs,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_acc": history[best_epoch - 1]["val_acc"] if best_epoch > 0 else 0.0,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "avg_epoch_time_sec": round(avg_epoch_time, 3),
        "total_train_time_sec": round(sum(r["epoch_time_sec"] for r in history), 3),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.model.upper()}] DONE -> {json.dumps(summary)}")


if __name__ == "__main__":
    main()
