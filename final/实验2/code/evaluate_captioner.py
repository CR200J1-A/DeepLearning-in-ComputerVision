"""Evaluate best Vanilla RNN and LSTM checkpoints on the 5,000-image Test Set.

Computes:
- Corpus-level BLEU-1..BLEU-4 via pycocoevalcap using all 5 references per test image
- Length-bucketed BLEU-1 / BLEU-4 (Short 1-10, Medium 11-20, Long 21-30 tokens)
- Parameter count, best validation epoch, avg epoch time, and single-image GPU inference latency
- English-labeled training & comparison figures + evaluation_results.json + experiment_summary.md
"""
import csv
import json
from pathlib import Path
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pycocoevalcap.bleu.bleu import Bleu
import torch

from models import build_model
from train_captioner import load_split_features_fp16

BASE = Path(r"D:\MyProgarm\DeepLearning in ComputerVision\experiment2")
DATA_DIR = BASE / "result/data"
CKPT_DIR = BASE / "result/checkpoints"
LOG_DIR = BASE / "result/logs"
FIG_DIR = BASE / "result/figures"

TOKEN_RE = re.compile(r"[a-z0-9]+")

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def clean_text(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.lower()))


def ids_to_caption(token_ids, itos):
    words = []
    for tid in token_ids:
        w = itos[tid]
        if w in ("<PAD>", "<START>", "<END>"):
            continue
        words.append(w)
    return " ".join(words)


def compute_corpus_bleu(gts: dict, res: dict):
    if not gts:
        return {"BLEU-1": 0.0, "BLEU-2": 0.0, "BLEU-3": 0.0, "BLEU-4": 0.0, "count": 0}
    scorer = Bleu(4)
    scores, _ = scorer.compute_score(gts, res)
    return {
        "BLEU-1": round(float(scores[0]) * 100.0, 2),
        "BLEU-2": round(float(scores[1]) * 100.0, 2),
        "BLEU-3": round(float(scores[2]) * 100.0, 2),
        "BLEU-4": round(float(scores[3]) * 100.0, 2),
        "count": len(gts),
    }


def measure_inference_ms(model, feat_mat, device, warmup=50, n_runs=500):
    model.eval()
    n_runs = min(n_runs, feat_mat.size(0))
    with torch.inference_mode():
        for i in range(warmup):
            x = feat_mat[i : i + 1].to(device=device, dtype=torch.float32)
            _ = model.greedy_decode(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(n_runs):
            x = feat_mat[i : i + 1].to(device=device, dtype=torch.float32)
            _ = model.greedy_decode(x)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    return round(elapsed_ms, 3)


def evaluate_model(model_type: str, test_feats, test_id2row, test_refs, vocab, device):
    ckpt = torch.load(CKPT_DIR / f"{model_type}_best.pt", map_location=device, weights_only=False)
    model = build_model(
        model_type,
        vocab_size=ckpt["vocab_size"],
        feat_dim=ckpt["feat_dim"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        pad_idx=ckpt["pad_idx"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    itos = vocab["itos"]
    start_idx = vocab["start_idx"]
    end_idx = vocab["end_idx"]
    max_len = vocab["max_len"]

    test_ids = sorted(int(k) for k in test_refs.keys())
    rows = [test_id2row[i] for i in test_ids]
    ordered_feats = test_feats[rows]

    preds_by_id = {}
    batch_size = 256
    with torch.inference_mode():
        for s in range(0, len(test_ids), batch_size):
            bf = ordered_feats[s : s + batch_size].to(device=device, dtype=torch.float32)
            tok_lists = model.greedy_decode(bf, start_idx=start_idx, end_idx=end_idx, max_len=max_len)
            for img_id, toks in zip(test_ids[s : s + batch_size], tok_lists):
                preds_by_id[img_id] = ids_to_caption(toks, itos)

    gts_all = {}
    res_all = {}
    buckets = {
        "short_1_10": ({}, {}),
        "medium_11_20": ({}, {}),
        "long_21_30": ({}, {}),
    }

    for img_id in test_ids:
        ref_caps = [clean_text(c) for c in test_refs[str(img_id)]["captions"]]
        pred_cap = preds_by_id[img_id]
        gts_all[img_id] = ref_caps
        res_all[img_id] = [pred_cap]

        max_ref_len = max(len(c.split()) for c in ref_caps)
        if max_ref_len <= 10:
            bkey = "short_1_10"
        elif max_ref_len <= 20:
            bkey = "medium_11_20"
        else:
            bkey = "long_21_30"
        buckets[bkey][0][img_id] = ref_caps
        buckets[bkey][1][img_id] = [pred_cap]

    overall_bleu = compute_corpus_bleu(gts_all, res_all)
    bucket_bleu = {k: compute_corpus_bleu(g, r) for k, (g, r) in buckets.items()}
    infer_ms = measure_inference_ms(model, ordered_feats, device)
    summary = json.loads((LOG_DIR / f"{model_type}_summary.json").read_text(encoding="utf-8"))

    return {
        "model_type": model_type,
        "param_count": ckpt["param_count"],
        "best_epoch": ckpt["best_epoch"],
        "best_val_loss": round(float(ckpt["best_val_loss"]), 4),
        "best_val_acc": round(float(summary["best_val_acc"]) * 100.0, 2),
        "avg_epoch_time_sec": summary["avg_epoch_time_sec"],
        "total_train_time_sec": summary["total_train_time_sec"],
        "inference_ms_per_image": infer_ms,
        "overall_bleu": overall_bleu,
        "length_buckets": bucket_bleu,
        "preds_by_id": preds_by_id,
    }


def load_history(model_type: str):
    rows = []
    with (LOG_DIR / f"{model_type}_history.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "epoch": int(r["epoch"]),
                    "train_loss": float(r["train_loss"]),
                    "val_loss": float(r["val_loss"]),
                    "train_acc": float(r["train_acc"]) * 100.0,
                    "val_acc": float(r["val_acc"]) * 100.0,
                    "epoch_time_sec": float(r["epoch_time_sec"]),
                }
            )
    return rows


def plot_single_model_curves(model_type: str, hist: list, best_epoch: int, out_path: Path):
    epochs = [r["epoch"] for r in hist]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), dpi=180)
    title_name = "Vanilla RNN (tanh)" if model_type == "rnn" else "LSTM"

    axes[0].plot(epochs, [r["train_loss"] for r in hist], label="Train Loss", color="#2980b9", marker="o", ms=3.5)
    axes[0].plot(epochs, [r["val_loss"] for r in hist], label="Validation Loss", color="#e67e22", marker="s", ms=3.5)
    axes[0].axvline(best_epoch, color="#7f8c8d", linestyle="--", linewidth=1.2, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title(f"{title_name} - Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, [r["train_acc"] for r in hist], label="Train Token Acc", color="#2980b9", marker="o", ms=3.5)
    axes[1].plot(epochs, [r["val_acc"] for r in hist], label="Val Token Acc", color="#e67e22", marker="s", ms=3.5)
    axes[1].axvline(best_epoch, color="#7f8c8d", linestyle="--", linewidth=1.2, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title(f"{title_name} - Token Accuracy Curve", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(rnn_hist, lstm_hist, rnn_res, lstm_res, out_path: Path):
    epochs = [r["epoch"] for r in rnn_hist]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), dpi=180)

    # Panel 1: Val Loss
    axes[0].plot(epochs, [r["val_loss"] for r in rnn_hist], label="Vanilla RNN", color="#d35400", marker="o", ms=3.5)
    axes[0].plot(epochs, [r["val_loss"] for r in lstm_hist], label="LSTM", color="#2980b9", marker="s", ms=3.5)
    axes[0].set_title("Validation Loss Comparison", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].grid(alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=False)

    # Panel 2: Overall BLEU-1..4
    metrics = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]
    x = np.arange(len(metrics))
    w = 0.35
    r_vals = [rnn_res["overall_bleu"][m] for m in metrics]
    l_vals = [lstm_res["overall_bleu"][m] for m in metrics]
    b1 = axes[1].bar(x - w / 2, r_vals, w, label="Vanilla RNN", color="#e59866")
    b2 = axes[1].bar(x + w / 2, l_vals, w, label="LSTM", color="#5dade2")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics)
    axes[1].set_ylim(0, max(max(r_vals), max(l_vals)) + 10)
    axes[1].set_title("Test Set Corpus BLEU (%)", fontweight="bold")
    axes[1].set_ylabel("BLEU Score (%)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=False)

    # Panel 3: Length-bucketed BLEU-4
    bkeys = ["short_1_10", "medium_11_20", "long_21_30"]
    blabels = [
        f"Short (1-10)\nn={rnn_res['length_buckets']['short_1_10']['count']}",
        f"Medium (11-20)\nn={rnn_res['length_buckets']['medium_11_20']['count']}",
        f"Long (21-30)\nn={rnn_res['length_buckets']['long_21_30']['count']}",
    ]
    xb = np.arange(len(bkeys))
    rb4 = [rnn_res["length_buckets"][k]["BLEU-4"] for k in bkeys]
    lb4 = [lstm_res["length_buckets"][k]["BLEU-4"] for k in bkeys]
    b3 = axes[2].bar(xb - w / 2, rb4, w, label="Vanilla RNN", color="#e59866")
    b4 = axes[2].bar(xb + w / 2, lb4, w, label="LSTM", color="#5dade2")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    axes[2].set_xticks(xb)
    axes[2].set_xticklabels(blabels, fontsize=8.5)
    axes[2].set_ylim(0, max(max(rb4), max(lb4), 10) + 6)
    axes[2].set_title("BLEU-4 by Caption Length", fontweight="bold")
    axes[2].set_ylabel("BLEU-4 (%)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)
    axes[2].legend(frameon=False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = json.loads((DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
    test_refs = json.loads((DATA_DIR / "test_refs.json").read_text(encoding="utf-8"))
    test_feats, test_id2row = load_split_features_fp16("test")

    rnn_res = evaluate_model("rnn", test_feats, test_id2row, test_refs, vocab, device)
    lstm_res = evaluate_model("lstm", test_feats, test_id2row, test_refs, vocab, device)

    rnn_hist = load_history("rnn")
    lstm_hist = load_history("lstm")

    plot_single_model_curves("rnn", rnn_hist, rnn_res["best_epoch"], FIG_DIR / "rnn_curves.png")
    plot_single_model_curves("lstm", lstm_hist, lstm_res["best_epoch"], FIG_DIR / "lstm_curves.png")
    plot_comparison(rnn_hist, lstm_hist, rnn_res, lstm_res, FIG_DIR / "rnn_vs_lstm_comparison.png")

    # Select 20 evenly spaced qualitative examples
    all_test_ids = sorted(int(k) for k in test_refs.keys())
    step = max(1, len(all_test_ids) // 20)
    sample_ids = all_test_ids[::step][:20]
    examples = []
    for img_id in sample_ids:
        examples.append(
            {
                "image_id": img_id,
                "file_name": test_refs[str(img_id)]["file_name"],
                "references": test_refs[str(img_id)]["captions"],
                "rnn_caption": rnn_res["preds_by_id"][img_id],
                "lstm_caption": lstm_res["preds_by_id"][img_id],
            }
        )

    out_json = {
        "rnn": {k: v for k, v in rnn_res.items() if k != "preds_by_id"},
        "lstm": {k: v for k, v in lstm_res.items() if k != "preds_by_id"},
        "qualitative_examples": examples,
    }
    (BASE / "result/evaluation_results.json").write_text(
        json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = f"""# MS COCO 2017 Image Captioning Experiment Summary

## Overall Test Set Comparison (5,000 Images, 5 References / Image)

| Metric | Vanilla RNN (tanh) | LSTM |
| :--- | :---: | :---: |
| Parameters | {rnn_res['param_count']:,} | {lstm_res['param_count']:,} |
| Best Validation Epoch | {rnn_res['best_epoch']} | {lstm_res['best_epoch']} |
| Best Validation Loss | {rnn_res['best_val_loss']:.4f} | {lstm_res['best_val_loss']:.4f} |
| Best Validation Token Acc | {rnn_res['best_val_acc']:.2f}% | {lstm_res['best_val_acc']:.2f}% |
| Avg Train Time / Epoch | {rnn_res['avg_epoch_time_sec']:.2f} s | {lstm_res['avg_epoch_time_sec']:.2f} s |
| Inference Latency / Image | {rnn_res['inference_ms_per_image']:.3f} ms | {lstm_res['inference_ms_per_image']:.3f} ms |
| Corpus BLEU-1 | {rnn_res['overall_bleu']['BLEU-1']:.2f}% | {lstm_res['overall_bleu']['BLEU-1']:.2f}% |
| Corpus BLEU-2 | {rnn_res['overall_bleu']['BLEU-2']:.2f}% | {lstm_res['overall_bleu']['BLEU-2']:.2f}% |
| Corpus BLEU-3 | {rnn_res['overall_bleu']['BLEU-3']:.2f}% | {lstm_res['overall_bleu']['BLEU-3']:.2f}% |
| Corpus BLEU-4 | {rnn_res['overall_bleu']['BLEU-4']:.2f}% | {lstm_res['overall_bleu']['BLEU-4']:.2f}% |

## Length-Bucketed BLEU Comparison

| Length Bucket | Images | RNN BLEU-1 | LSTM BLEU-1 | RNN BLEU-4 | LSTM BLEU-4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Short (1-10 tokens) | {rnn_res['length_buckets']['short_1_10']['count']} | {rnn_res['length_buckets']['short_1_10']['BLEU-1']:.2f}% | {lstm_res['length_buckets']['short_1_10']['BLEU-1']:.2f}% | {rnn_res['length_buckets']['short_1_10']['BLEU-4']:.2f}% | {lstm_res['length_buckets']['short_1_10']['BLEU-4']:.2f}% |
| Medium (11-20 tokens) | {rnn_res['length_buckets']['medium_11_20']['count']} | {rnn_res['length_buckets']['medium_11_20']['BLEU-1']:.2f}% | {lstm_res['length_buckets']['medium_11_20']['BLEU-1']:.2f}% | {rnn_res['length_buckets']['medium_11_20']['BLEU-4']:.2f}% | {lstm_res['length_buckets']['medium_11_20']['BLEU-4']:.2f}% |
| Long (21-30 tokens) | {rnn_res['length_buckets']['long_21_30']['count']} | {rnn_res['length_buckets']['long_21_30']['BLEU-1']:.2f}% | {lstm_res['length_buckets']['long_21_30']['BLEU-1']:.2f}% | {rnn_res['length_buckets']['long_21_30']['BLEU-4']:.2f}% | {lstm_res['length_buckets']['long_21_30']['BLEU-4']:.2f}% |
"""
    (BASE / "result/experiment_summary.md").write_text(md, encoding="utf-8")
    print(json.dumps({"rnn": out_json["rnn"], "lstm": out_json["lstm"]}, indent=2))


if __name__ == "__main__":
    main()
