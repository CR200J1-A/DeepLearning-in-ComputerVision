# BatchNorm2d vs LayerNorm2d Ablation Study Summary

## 1. Setup & Protocol

- **Device**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
- **Dataset**: Formal 20-class CASIA-HWDB1.1 split (`experiment1/result/dataset`)
  - Train: **4,076** images | Validation: **717** images | Test: **1,193** images
- **Models**: `BasicCNNBN` (`nn.BatchNorm2d`) vs `BasicCNNLN` (explicit NCHW `LayerNorm2d` over `dim=(1, 2, 3)` with learnable per-channel `gamma/beta`, **no `GroupNorm` wrapper**). Both have **289,460** trainable parameters and receive **identical initial Conv2d/Linear weights** per seed.
- **Training**: 50 epochs, `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(eta_min=1e-5)`, `CrossEntropyLoss`, mild training augmentation (`RandomAffine`), `batch_size ∈ {8, 16, 32, 64}`, `seed ∈ {42, 43, 44}` (**24 runs total**).
- **Smoke Test**: `BN logits=(16,20), loss=3.1083, params=289,460` | `LN logits=(16,20), loss=3.0981, params=289,460`.

## 2. Quantitative Summary (Mean ± Std over 3 Seeds)

| Exp | Norm | Batch Size | Val Acc (%) | Test Acc (%) | Final Train Acc (%) | Best Epoch | Time / Epoch (s) | Peak VRAM (MB) | Latency BS=1 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A1 | BN | 8 | **97.81 ± 0.21** | **96.54 ± 0.34** | 98.93 | 46.0 | 4.948 | **69.61** | **0.7458** |
| A2 | BN | 16 | 97.49 ± 0.28 | 95.78 ± 0.21 | 99.17 | **29.7** | 2.663 | 81.15 | **0.7458** |
| A3 | BN | 32 | 97.58 ± 0.21 | 95.56 ± 0.55 | 99.06 | 31.0 | 1.886 | 146.91 | **0.7458** |
| A4 | BN | 64 | 97.58 ± 0.21 | 95.78 ± 0.51 | 99.15 | 38.0 | **1.811** | 288.23 | **0.7458** |
| B1 | LN | 8 | 96.75 ± 0.29 | 95.05 ± 0.15 | 97.19 | 44.0 | 4.412 | 133.50 | 1.3673 |
| B2 | LN | 16 | 94.75 ± 0.45 | 92.74 ± 0.73 | 94.55 | 45.0 | 3.336 | 133.73 | 1.3673 |
| B3 | LN | 32 | 94.05 ± 0.89 | 92.76 ± 0.27 | 93.06 | 46.7 | 2.572 | 257.84 | 1.3673 |
| B4 | LN | 64 | 91.82 ± 1.62 | 91.51 ± 0.86 | 90.64 | 47.7 | 2.795 | 512.34 | 1.3673 |

## 3. Key Findings

1. **Overall Winner — BatchNorm2d**: BN outperforms explicit `LayerNorm2d` at every single batch size by **+1.06 to +5.76 pts** on Validation and **+1.49 to +4.27 pts** on Test, while running **1.83× faster at BS=1 inference** (`0.7458 ms` vs `1.3673 ms`) and using ~**1.8× less peak VRAM** at `BS=32/64`.
2. **Batch Size Sensitivity — Surprising Empirical Result**:
   - **BN is highly insensitive** on this `64×64` CNN task: Val accuracy spans only **0.32 pts** (`97.49%–97.81%`, std `0.21%–0.28%`). Even at `BS=8`, spatial averaging over `H×W` provides `8×64×64 = 32,768` (shallow) to `8×16×16 = 2,048` (deep) elements per channel, preventing noisy statistics.
   - **LN exhibits much larger sensitivity under a fixed 50-epoch budget**: Val accuracy drops by **4.93 pts** from `BS=8` (`96.75 ± 0.29%`) to `BS=64` (`91.82 ± 1.62%`), and `best_epoch` is pushed to `44.0–47.7` (underfitting because fewer gradient updates occur per epoch: `64` steps at `BS=64` vs `510` steps at `BS=8`, and `final_train_acc` drops from `97.19%` to `90.64%`).
3. **Optimal Setting**:
   - Best accuracy: **BN with `BS=8`** (`val = 97.81 ± 0.21%`, `test = 96.54 ± 0.34%`).
   - Best speed/accuracy balance: **BN with `BS=32` or `BS=64`** (`val = 97.58%`, `test = 95.56%–95.78%`, **`1.811–1.886 s/epoch`** — nearly **2.7× faster** than `BS=8`).

## 4. Saved Deliverables

- **Metrics**: `results/metrics.csv`, `results/summary.csv`, `results/summary.json`
- **Figures**: `figures/fig1_train_loss.png` through `figures/fig6_summary.png`
- **Report Sections**: `section_3_2.md`, `section_4_3.md`
- **Checkpoints & Logs**: `checkpoints/`, `logs/`
