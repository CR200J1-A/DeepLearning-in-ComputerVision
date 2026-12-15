"""Aggregate all 24 runs, measure unified BS=1 CUDA inference latency, and export CSV/JSON summaries."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ABLATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ABLATION_DIR))
from models.basiccnn_bn import BasicCNNBN
from models.basiccnn_ln import BasicCNNLN

LOG_DIR = ABLATION_DIR / "logs"
RES_DIR = ABLATION_DIR / "results"
BATCH_SIZES = [8, 16, 32, 64]
NORMS = ["bn", "ln"]
SEEDS = [42, 43, 44]


def measure_latency(model, device, warmup=100, runs=1000) -> dict:
    model.eval()
    x = torch.randn(1, 1, 64, 64, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize(device)
        ts = np.empty(runs, dtype=np.float64)
        for i in range(runs):
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize(device)
            ts[i] = (time.perf_counter() - t0) * 1000.0
    return {
        "mean_ms": round(float(ts.mean()), 4),
        "median_ms": round(float(np.median(ts)), 4),
        "p95_ms": round(float(np.percentile(ts, 95)), 4),
    }


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bn_lat = measure_latency(BasicCNNBN(20, 0.2).to(device), device)
    ln_lat = measure_latency(BasicCNNLN(20, 0.2).to(device), device)
    print("Inference latency (BS=1):", {"bn": bn_lat, "ln": ln_lat})

    rows = []
    for norm in NORMS:
        for bs in BATCH_SIZES:
            for seed in SEEDS:
                meta = json.loads((LOG_DIR / f"{norm}_bs{bs}_seed{seed}_meta.json").read_text(encoding="utf-8"))
                meta["infer_mean_ms"] = bn_lat["mean_ms"] if norm == "bn" else ln_lat["mean_ms"]
                rows.append(meta)

    with open(RES_DIR / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary_rows = []
    summary_dict = {"device": torch.cuda.get_device_name(0), "latency_bs1": {"bn": bn_lat, "ln": ln_lat}, "groups": []}
    exp_idx = {"bn": "A", "ln": "B"}
    for norm in NORMS:
        for j, bs in enumerate(BATCH_SIZES, 1):
            grp = [r for r in rows if r["norm"] == norm and r["batch_size"] == bs]
            val_accs = [r["best_val_acc"] * 100 for r in grp]
            test_accs = [r["test_acc"] * 100 for r in grp]
            tr_accs = [r["final_train_acc"] * 100 for r in grp]
            best_eps = [r["best_epoch"] for r in grp]
            ep_secs = [r["avg_epoch_sec"] for r in grp]
            tot_secs = [r["total_train_sec"] for r in grp]
            mems = [r["peak_gpu_mem_mb"] for r in grp]
            item = {
                "exp_id": f"{exp_idx[norm]}{j}",
                "norm": norm.upper(),
                "batch_size": bs,
                "params": grp[0]["params"],
                "val_acc_mean": round(float(np.mean(val_accs)), 2),
                "val_acc_std": round(float(np.std(val_accs, ddof=1)), 2),
                "test_acc_mean": round(float(np.mean(test_accs)), 2),
                "test_acc_std": round(float(np.std(test_accs, ddof=1)), 2),
                "final_train_acc_mean": round(float(np.mean(tr_accs)), 2),
                "best_epoch_mean": round(float(np.mean(best_eps)), 1),
                "avg_epoch_sec_mean": round(float(np.mean(ep_secs)), 3),
                "total_train_sec_mean": round(float(np.mean(tot_secs)), 2),
                "peak_gpu_mem_mb_mean": round(float(np.mean(mems)), 2),
                "infer_mean_ms": grp[0]["infer_mean_ms"],
            }
            summary_rows.append(item)
            summary_dict["groups"].append(item)

    with open(RES_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    (RES_DIR / "summary.json").write_text(json.dumps(summary_dict, indent=2), encoding="utf-8")
    for s in summary_rows:
        print(f"{s['exp_id']} {s['norm']} BS={s['batch_size']:2d} | val={s['val_acc_mean']:.2f}±{s['val_acc_std']:.2f}% | test={s['test_acc_mean']:.2f}±{s['test_acc_std']:.2f}% | ep={s['best_epoch_mean']} | {s['avg_epoch_sec_mean']:.3f}s/ep | {s['infer_mean_ms']:.4f}ms")


if __name__ == "__main__":
    main()
