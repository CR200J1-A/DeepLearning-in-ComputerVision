import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pycocoevalcap.bleu.bleu import Bleu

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


def ids_to_sentence(token_ids: list[int], itos: list[str]) -> str:
    words = []
    for tid in token_ids:
        if tid in (PAD_IDX, START_IDX):
            continue
        if tid == END_IDX:
            break
        words.append(itos[tid] if tid < len(itos) else "<UNK>")
    return " ".join(words)


def compute_bleu(gts: dict[int, list[str]], res: dict[int, list[str]]) -> tuple[float, float]:
    """Compute corpus BLEU-1 and BLEU-4 using pycocoevalcap."""
    scorer = Bleu(4)
    scores, _ = scorer.compute_score(gts, res)
    return float(scores[0]), float(scores[3])


def load_trained_model(model_type: str, vocab_size: int, device: torch.device):
    ckpt_path = CKPT_DIR / f"{model_type}_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if model_type == "rnn":
        model = VanillaRNNCaptioning(vocab_size=vocab_size, embed_dim=256, hidden_dim=512, feat_dim=2048, pad_idx=PAD_IDX)
    else:
        model = LSTMCaptioning(vocab_size=vocab_size, embed_dim=256, hidden_dim=512, feat_dim=2048, pad_idx=PAD_IDX)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


def evaluate_model(model_type: str, test_samples: list[dict], feat_blob: dict, itos: list[str], device: torch.device):
    model, ckpt = load_trained_model(model_type, len(itos), device)
    param_count = sum(p.numel() for p in model.parameters())
    features = feat_blob["features"]
    id_to_idx = feat_blob["id_to_idx"]

    gts_all = {}
    res_all = {}
    buckets = {"short": {}, "medium": {}, "long": {}}
    bucket_res = {"short": {}, "medium": {}, "long": {}}
    examples = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for idx, item in enumerate(test_samples):
        img_id = item["image_id"]
        feat = features[id_to_idx[img_id]].to(device, dtype=torch.float32)
        pred_ids = model.greedy_decode(feat, START_IDX, END_IDX, max_len=30)
        pred_str = ids_to_sentence(pred_ids, itos)
        refs = item["tokenized_captions"]

        gts_all[img_id] = refs
        res_all[img_id] = [pred_str]

        avg_len = sum(len(r.split()) for r in refs) / max(len(refs), 1)
        if avg_len <= 10:
            bkey = "short"
        elif avg_len <= 20:
            bkey = "medium"
        else:
            bkey = "long"
        buckets[bkey][img_id] = refs
        bucket_res[bkey][img_id] = [pred_str]

        if idx < 20:
            examples.append(
                {
                    "image_id": img_id,
                    "file_name": item["file_name"],
                    "prediction": pred_str,
                    "references": refs,
                }
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_infer_sec = time.perf_counter() - t0
    infer_ms_per_img = (total_infer_sec / len(test_samples)) * 1000.0

    bleu1, bleu4 = compute_bleu(gts_all, res_all)
    length_results = {}
    for bkey in ["short", "medium", "long"]:
        if len(buckets[bkey]) > 0:
            b1, b4 = compute_bleu(buckets[bkey], bucket_res[bkey])
        else:
            b1, b4 = 0.0, 0.0
        length_results[bkey] = {
            "count": len(buckets[bkey]),
            "bleu1": round(b1 * 100.0, 2),
            "bleu4": round(b4 * 100.0, 2),
        }

    with open(LOG_DIR / f"{model_type}_summary.json", "r", encoding="utf-8") as f:
        train_summary = json.load(f)

    return {
        "model": model_type,
        "param_count": param_count,
        "best_epoch": ckpt["epoch"],
        "best_val_loss": round(float(ckpt["val_loss"]), 4),
        "avg_epoch_time_sec": train_summary["avg_epoch_time_sec"],
        "infer_ms_per_image": round(infer_ms_per_img, 3),
        "bleu1": round(bleu1 * 100.0, 2),
        "bleu4": round(bleu4 * 100.0, 2),
        "length_buckets": length_results,
        "examples": examples,
    }


def plot_comparisons(rnn_res: dict, lstm_res: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Combined loss comparison
    with open(LOG_DIR / "rnn_summary.json", "r", encoding="utf-8") as f:
        rnn_hist = json.load(f)["history"]
    with open(LOG_DIR / "lstm_summary.json", "r", encoding="utf-8") as f:
        lstm_hist = json.load(f)["history"]

    epochs = [r["epoch"] for r in rnn_hist]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    axes[0].plot(epochs, [r["train_loss"] for r in rnn_hist], linestyle="--", label="RNN Train")
    axes[0].plot(epochs, [r["val_loss"] for r in rnn_hist], marker="o", markersize=3, label="RNN Val")
    axes[0].plot(epochs, [r["train_loss"] for r in lstm_hist], linestyle="--", label="LSTM Train")
    axes[0].plot(epochs, [r["val_loss"] for r in lstm_hist], marker="s", markersize=3, label="LSTM Val")
    axes[0].set_title("Loss Comparison: Vanilla RNN vs LSTM")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # 2. BLEU by sentence length
    labels = ["Overall", "Short (1-10)", "Medium (11-20)", "Long (21-30)"]
    rnn_b4 = [
        rnn_res["bleu4"],
        rnn_res["length_buckets"]["short"]["bleu4"],
        rnn_res["length_buckets"]["medium"]["bleu4"],
        rnn_res["length_buckets"]["long"]["bleu4"],
    ]
    lstm_b4 = [
        lstm_res["bleu4"],
        lstm_res["length_buckets"]["short"]["bleu4"],
        lstm_res["length_buckets"]["medium"]["bleu4"],
        lstm_res["length_buckets"]["long"]["bleu4"],
    ]
    x = range(len(labels))
    w = 0.35
    axes[1].bar([i - w / 2 for i in x], rnn_b4, width=w, label="Vanilla RNN")
    axes[1].bar([i + w / 2 for i in x], lstm_b4, width=w, label="LSTM")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels, rotation=12)
    axes[1].set_title("BLEU-4 (%) by Caption Length")
    axes[1].set_ylabel("BLEU-4 (%)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "rnn_vs_lstm_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(DATA_DIR / "vocab.json", "r", encoding="utf-8") as f:
        itos = json.load(f)["itos"]
    with open(DATA_DIR / "test_samples.json", "r", encoding="utf-8") as f:
        test_samples = json.load(f)
    feat_blob = torch.load(FEAT_DIR / "test_features.pt", map_location="cpu", weights_only=True)

    rnn_res = evaluate_model("rnn", test_samples, feat_blob, itos, device)
    lstm_res = evaluate_model("lstm", test_samples, feat_blob, itos, device)
    plot_comparisons(rnn_res, lstm_res)

    combined = {"rnn": rnn_res, "lstm": lstm_res}
    out_path = BASE_DIR / "result" / "evaluation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    print(f"RNN  -> BLEU-1: {rnn_res['bleu1']:.2f}%, BLEU-4: {rnn_res['bleu4']:.2f}%, infer: {rnn_res['infer_ms_per_image']:.3f} ms/img")
    print(f"LSTM -> BLEU-1: {lstm_res['bleu1']:.2f}%, BLEU-4: {lstm_res['bleu4']:.2f}%, infer: {lstm_res['infer_ms_per_image']:.3f} ms/img")
    print(f"Saved evaluation results to {out_path}")


if __name__ == "__main__":
    main()
