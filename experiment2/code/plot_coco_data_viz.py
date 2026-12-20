"""Generate COCO 2017 sample grid and caption length / vocabulary statistics figures
for Section 2.1 of experiment2/report/课程实验报告.typ.

Reads directly from dataset/coco2017/annotations/captions_{train,val}2017.json
and reproduces the exact seed=42 split (113,287 train / 5,000 val / 5,000 test).
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BASE = Path(r"D:\MyProgarm\DeepLearning in ComputerVision\experiment2")
COCO_DIR = BASE / "dataset/coco2017"
ANN_DIR = COCO_DIR / "annotations"
FIG_DIR = BASE / "report/figures"

TOKEN_RE = re.compile(r"[a-z0-9]+")

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


def load_coco_captions(json_path: Path, split_folder: str):
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    id_to_file = {img["id"]: f"{split_folder}/{img['file_name']}" for img in raw["images"]}
    id_to_caps = defaultdict(list)
    for ann in raw["annotations"]:
        id_to_caps[ann["image_id"]].append(ann["caption"].strip())
    return id_to_file, id_to_caps


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    train_id_to_file, train_id_to_caps = load_coco_captions(
        ANN_DIR / "captions_train2017.json", "train2017"
    )
    val_id_to_file, val_id_to_caps = load_coco_captions(
        ANN_DIR / "captions_val2017.json", "val2017"
    )

    all_train_ids = sorted(train_id_to_caps.keys())
    rng = random.Random(42)
    shuffled = list(all_train_ids)
    rng.shuffle(shuffled)
    test_ids = set(shuffled[:5000])
    train_ids = sorted([i for i in all_train_ids if i not in test_ids])
    test_ids_sorted = sorted(test_ids)
    val_ids_sorted = sorted(val_id_to_caps.keys())

    # Verify zero overlap
    assert len(set(train_ids) & set(test_ids_sorted)) == 0
    assert len(set(val_ids_sorted) & set(test_ids_sorted)) == 0

    tr_lens, va_lens, te_lens = [], [], []
    word_freq = Counter()
    for img_id in train_ids:
        for cap in train_id_to_caps[img_id]:
            toks = tokenize(cap)
            tr_lens.append(len(toks))
            word_freq.update(toks)
    for img_id in val_ids_sorted:
        for cap in val_id_to_caps[img_id]:
            va_lens.append(len(tokenize(cap)))
    for img_id in test_ids_sorted:
        for cap in train_id_to_caps[img_id]:
            te_lens.append(len(tokenize(cap)))

    tr_arr = np.array(tr_lens)
    raw_vocab = len(word_freq)
    vocab_min2 = sum(1 for _, c in word_freq.items() if c >= 2) + 4  # + PAD, UNK, START, END

    stats = {
        "train_images": len(train_ids),
        "train_captions": len(tr_lens),
        "val_images": len(val_ids_sorted),
        "val_captions": len(va_lens),
        "test_images": len(test_ids_sorted),
        "test_captions": len(te_lens),
        "raw_tokens_in_train": raw_vocab,
        "vocab_size_min_freq_2": vocab_min2,
        "train_mean_len": round(float(tr_arr.mean()), 2),
        "train_median_len": float(np.median(tr_arr)),
        "train_p95_len": float(np.percentile(tr_arr, 95)),
        "train_max_len": int(tr_arr.max()),
        "train_le30_pct": round(float((tr_arr <= 30).mean() * 100.0), 2),
        "train_short_1_10_pct": round(float(((tr_arr >= 1) & (tr_arr <= 10)).mean() * 100.0), 2),
        "train_med_11_20_pct": round(float(((tr_arr >= 11) & (tr_arr <= 20)).mean() * 100.0), 2),
        "train_long_21_30_pct": round(float(((tr_arr >= 21) & (tr_arr <= 30)).mean() * 100.0), 2),
        "val_mean_len": round(float(np.mean(va_lens)), 2),
        "test_mean_len": round(float(np.mean(te_lens)), 2),
        "top15_words": word_freq.most_common(15),
    }
    print(json.dumps(stats, indent=2))

    # Figure 1: Caption length distribution + Top-15 frequent words (English labels)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

    bins = np.arange(1, 36) - 0.5
    axes[0].hist(
        np.clip(tr_arr, 1, 35),
        bins=bins,
        color="#6bb2e2",
        edgecolor="white",
        linewidth=0.6,
    )
    axes[0].axvline(
        tr_arr.mean(),
        color="#c0392b",
        linestyle="--",
        linewidth=1.6,
        label=f"Mean ({tr_arr.mean():.2f})",
    )
    axes[0].axvline(
        30,
        color="#2c3e50",
        linestyle=":",
        linewidth=1.8,
        label="Max Len (30)",
    )
    axes[0].set_title("Training Caption Length Distribution", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Caption Length (tokens)", fontsize=10.5)
    axes[0].set_ylabel("Number of Captions", fontsize=10.5)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9.5)

    words, counts = zip(*stats["top15_words"][::-1])
    y_pos = np.arange(len(words))
    axes[1].barh(y_pos, [c / 1000.0 for c in counts], color="#8fcfb6", edgecolor="white")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(words, fontsize=9.5)
    axes[1].set_title("Top-15 Most Frequent Words (Train)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Frequency (thousands)", fontsize=10.5)
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "coco_stats.svg", bbox_inches="tight")
    plt.savefig(FIG_DIR / "coco_stats.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: 6 diverse representative COCO train2017 samples with real captions
    pick_indices = [0, 120, 450, 1200, 2500, 4200]
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.0), dpi=180)
    for ax, idx in zip(axes.flat, pick_indices):
        img_id = train_ids[idx]
        img = Image.open(COCO_DIR / train_id_to_file[img_id]).convert("RGB")
        ax.imshow(img)
        ax.axis("off")
        cap = train_id_to_caps[img_id][0].strip()
        if len(cap) > 48:
            cap = cap[:45].rstrip() + "..."
        ax.set_title(f"ID {img_id}\n\"{cap}\"", fontsize=9.5, pad=6)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "coco_samples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved coco_stats.svg, coco_stats.png, and coco_samples.png")


if __name__ == "__main__":
    main()
