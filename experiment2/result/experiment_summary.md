# MS COCO 2017 Image Captioning Experiment Summary

## 1. Setup & Cached Features

- **Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB VRAM), PyTorch `2.15.0+cu132`, `pycocoevalcap==1.2`.
- **Dataset Split (`seed = 42`)**:
  - Train: 113,287 images / 566,738 captions (`vocab_size = 15,949`, `min_freq = 2`)
  - Val: 5,000 images / 25,014 captions
  - Test: 5,000 images / 25,015 captions (held out from `train2017`, zero overlap)
- **Encoder**: Frozen ImageNet-pretrained `ResNet50` (`2048`-dim GAP output), extracted with AMP FP16 (`batch_size = 32`):
  - `val_features.pt`: `(5000, 2048)`, `19.6 MB` (`38.8 s`)
  - `test_features.pt`: `(5000, 2048)`, `19.6 MB` (`35.2 s`)
  - `train_features.pt`: `(113287, 2048)`, `444.3 MB` (`350.6 s`)
- **Smoke Test (1 batch, `batch_size = 32`, `seq_len = 20`)**:
  - RNN: `loss = 9.7132`, `grad_norm = 1.2276`
  - LSTM: `loss = 9.6714`, `grad_norm = 0.4156`
- **Training Hyperparameters**: `embed_dim = 256`, `hidden_dim = 512`, `batch_size = 128`, `Adam(lr = 0.001)`, `epochs = 20`, `max_len = 30`, `grad_clip = 5.0`, Teacher Forcing with `CrossEntropyLoss(ignore_index = 0)`.

## 2. Quantitative Comparison (Real Runs)

| Model | Parameters | Best Epoch | Best Val Loss | Avg Epoch Time | Inference / Image | BLEU-1 | BLEU-4 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla RNN (`tanh`)** | 13,708,109 | 3 | 2.5709 | 178.14 s | 3.634 ms | 67.51% | 24.07% |
| **LSTM** | 15,939,917 | 3 | **2.3530** | 178.96 s | 3.682 ms | **70.43%** | **26.80%** |

- **Training curves**: [`figures/rnn_curves.png`](figures/rnn_curves.png), [`figures/lstm_curves.png`](figures/lstm_curves.png), [`figures/rnn_vs_lstm_comparison.png`](figures/rnn_vs_lstm_comparison.png).
- Both models reached minimum validation loss at **Epoch 3**, after which training loss continued dropping (RNN: `2.9268 -> 2.2385` at Epoch 12; LSTM: `2.7845 -> 1.4792` at Epoch 20) while validation loss climbed due to overfitting on frozen single-vector ResNet50 features without dropout/regularization.

## 3. Performance by Reference Caption Length

Grouping each test image by the mean token length across its 5 reference captions:

| Length Bucket | Images | RNN BLEU-1 | RNN BLEU-4 | LSTM BLEU-1 | LSTM BLEU-4 | Δ BLEU-4 (LSTM − RNN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Short (1–10 tokens)** | 2,172 | 65.65% | 23.16% | **68.83%** | **25.75%** | **+2.59 pts** |
| **Medium (11–20 tokens)** | 2,828 | 68.54% | 24.63% | **71.09%** | **27.37%** | **+2.74 pts** |
| **Long (21–30 tokens)** | 0 | — | — | — | — | — |

*(Note: When averaged over all 5 human references per image, no test image has mean reference length > 20 tokens; all 5,000 test images fall into Short or Medium.)*

- Notice that LSTM outperforms Vanilla RNN by **+2.59 BLEU-4** on Short captions and widens its advantage to **+2.74 BLEU-4** on Medium captions.

## 4. Vanishing Gradient & Training Difficulty Analysis

In Vanilla RNN, the hidden state updates as:
$$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)$$
During Backpropagation Through Time (BPTT), the gradient from step $T$ to step $k$ contains the product of Jacobians:
$$\frac{\partial h_T}{\partial h_k} = \prod_{t=k+1}^{T} \operatorname{diag}\!\bigl(1 - \tanh^2(z_t)\bigr)\, W_{hh}^{\top}$$
Because $0 \le 1 - \tanh^2(z_t) \le 1$ (and saturates near $0$ whenever $|z_t|$ is large), repeated multiplication shrinks gradients exponentially with $T - k$. Consequently:
1. Early visual context injected at $h_0$ (the 2048-dim ResNet50 image feature) fades rapidly as the caption grows beyond 8–10 tokens, causing Vanilla RNN to fall back on high-frequency language-model priors or repeat phrases (e.g., `"a baby elephant standing next to a baby elephant"` on `image_id=263`, `"a woman and a woman..."` on `image_id=536`).
2. Even with `grad_clip = 5.0` preventing gradient explosion, Vanilla RNN struggles to fit long-range syntactic dependencies (`train_loss` plateaus around `2.24`, whereas LSTM reaches `1.48`).
3. **LSTM** introduces an additive cell-state highway $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ initialized from the image feature (`c_0, h_0`), allowing gradients to flow across steps through forget-gate modulation $f_t \approx 1$ without multiplicative $\tanh'$ attenuation, yielding lower validation loss (`2.3530` vs `2.5709`) and **+2.73 BLEU-4** overall (`26.80%` vs `24.07%`) with virtually identical per-epoch training time (`178.96 s` vs `178.14 s`) and inference latency (`3.682 ms` vs `3.634 ms`).

## 5. Selected Test Caption Examples

- **`000000000263.jpg`** (`elephants`):
  - **RNN**: `a baby elephant standing next to a baby elephant`
  - **LSTM**: `two elephants standing next to each other in a zoo`
  - **Ref**: `a couple of elephants standing next to each other`
- **`000000000536.jpg`** (`three women`):
  - **RNN**: `a woman and a woman are playing a video game`
  - **LSTM**: `a group of people standing in a living room`
  - **Ref**: `a group of beautiful young women standing around together`
- **`000000000634.jpg`** (`skateboarder`):
  - **RNN**: `a man riding a skateboard on a ramp`
  - **Ref**: `a man riding a skateboard on a ramp`

## 6. Self-Captured Images Interface

Initialized at `experiment2/self_captured/` (`val/`, `test/`, header-only `captions.csv`) without synthetic/fake images. Once real photos are placed into `val/` or `test/`, run:
```powershell
& "C:\Users\Jyi-Lenovo\miniconda3\envs\pytorch_learning\python.exe" experiment2\code\self_captured_eval.py --split test
```
to export side-by-side RNN and LSTM predictions to `result/self_captured_test_predictions.csv`.
