"""Unified evaluation & latency benchmark: HOG-MLP (epoch 49) vs BasicCNN (epoch 15)."""
from collections import Counter
import json
import time
from pathlib import Path

import numpy as np
import torch

from hog_features import OUT as HOG_OUT, hog
from train_full import ROOT, BasicCNN
from train_hog_mlp import classifier as build_hog_mlp

BASIC_CKPT = ROOT / "result/remote_20261212_2255/basic/result/basic/20261212_230023/basic/best.pt"
BASIC_TEST_NPZ = ROOT / "result/basic_remote_analysis/basic_test.npz"
BASIC_HAND_NPZ = ROOT / "result/basic_remote_analysis/basic_hand_test.npz"
HOG_CKPT = HOG_OUT / "best.pt"
HOG_TEST_NPZ = HOG_OUT / "test.npz"
HOG_HAND_NPZ = HOG_OUT / "hand_test.npz"
HOG_SUMMARY = HOG_OUT / "summary.json"
OUT_JSON = HOG_OUT / "comparison_epoch15.json"


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def bench_gpu(fn, warmup: int = 100, runs: int = 1000) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times[i] = (time.perf_counter() - t0) * 1000.0
    return {
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }


def paired_stats(basic_npz: Path, hog_npz: Path, idx_to_class: dict[int, str], top_k: int = 12) -> dict:
    b = np.load(basic_npz)
    h = np.load(hog_npz)
    assert np.array_equal(b["labels"], h["labels"]), f"Label mismatch between {basic_npz} and {hog_npz}"

    y = b["labels"]
    bp = b["predictions"]
    hp = h["predictions"]
    b_top1 = bp[:, 0] == y
    h_top1 = hp[:, 0] == y
    b_top5 = (bp == y[:, None]).any(axis=1)
    h_top5 = (hp == y[:, None]).any(axis=1)

    all_hog_errs = Counter()
    cjk_hog_errs = Counter()
    cjk_basic_only_fixed = Counter()
    for i in np.flatnonzero(~h_top1):
        t_ch = idx_to_class[int(y[i])]
        p_ch = idx_to_class[int(hp[i, 0])]
        all_hog_errs[(t_ch, p_ch)] += 1
        if is_cjk(t_ch) and is_cjk(p_ch):
            cjk_hog_errs[(t_ch, p_ch)] += 1
            if b_top1[i]:
                cjk_basic_only_fixed[(t_ch, p_ch)] += 1

    return {
        "samples": int(len(y)),
        "basic_correct": int(b_top1.sum()),
        "basic_top1": float(b_top1.mean()),
        "basic_top5": float(b_top5.mean()),
        "hog_correct": int(h_top1.sum()),
        "hog_top1": float(h_top1.mean()),
        "hog_top5": float(h_top5.mean()),
        "both_correct": int((b_top1 & h_top1).sum()),
        "only_basic": int((b_top1 & ~h_top1).sum()),
        "only_hog": int((~b_top1 & h_top1).sum()),
        "both_wrong": int((~b_top1 & ~h_top1).sum()),
        "top_hog_errors": [[t, p, c] for (t, p), c in all_hog_errs.most_common(top_k)],
        "top_cjk_hog_errors": [[t, p, c] for (t, p), c in cjk_hog_errs.most_common(top_k)],
        "top_cjk_hog_wrong_basic_right": [[t, p, c] for (t, p), c in cjk_basic_only_fixed.most_common(top_k)],
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b_ckpt = torch.load(BASIC_CKPT, map_location=device, weights_only=True)
    h_ckpt = torch.load(HOG_CKPT, map_location=device, weights_only=True)
    class_to_idx = b_ckpt["class_to_idx"]
    assert class_to_idx == h_ckpt["class_to_idx"], "class_to_idx mismatch!"
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(class_to_idx)

    basic = BasicCNN(num_classes).to(device).eval()
    basic.load_state_dict(b_ckpt["model_state_dict"])
    mlp = build_hog_mlp(num_classes).to(device).eval()
    mlp.load_state_dict(h_ckpt["model_state_dict"])

    hog_sum = json.loads(HOG_SUMMARY.read_text(encoding="utf-8"))

    with torch.no_grad():
        x_img = torch.randn(1, 1, 64, 64, device=device)
        x_u8 = torch.randint(0, 256, (1, 64, 64), device=device, dtype=torch.uint8)
        x_feat = hog(x_u8)

        basic_lat = bench_gpu(lambda: basic(x_img))
        hog_only_lat = bench_gpu(lambda: hog(x_u8))
        mlp_only_lat = bench_gpu(lambda: mlp(x_feat))
        hog_mlp_e2e_lat = bench_gpu(lambda: mlp(hog(x_u8)))

    result = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "basic_epoch": int(b_ckpt["epoch"]),
        "basic_params": int(sum(p.numel() for p in basic.parameters())),
        "hog_epoch": int(h_ckpt["epoch"]),
        "hog_params": int(sum(p.numel() for p in mlp.parameters())),
        "hog_train_seconds": float(hog_sum["training_seconds"]),
        "hog_selection_score": float(hog_sum["selection_score"]),
        "latency": {
            "basic_cnn_forward": basic_lat,
            "hog_extract_gpu": hog_only_lat,
            "mlp_forward_gpu": mlp_only_lat,
            "hog_mlp_end_to_end_gpu": hog_mlp_e2e_lat,
        },
        "official_test": paired_stats(BASIC_TEST_NPZ, HOG_TEST_NPZ, idx_to_class),
        "handwritten_test": paired_stats(BASIC_HAND_NPZ, HOG_HAND_NPZ, idx_to_class),
    }

    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
