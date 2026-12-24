"""Bonus b: Manual Vanilla tanh RNN forward & BPTT gradient verification against PyTorch nn.RNN.

Also measures empirical gradient norm ratio ||dh_0|| / ||dh_T|| across sequence lengths T
for Vanilla tanh RNN vs LSTM (using initialized and trained weights) to quantitatively
illustrate vanishing gradients / training difficulty.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

BASE = Path(r"D:\MyProgarm\DeepLearning in ComputerVision\experiment2")
CKPT_DIR = BASE / "result/checkpoints"
OUT_JSON = BASE / "result/manual_bptt_results.json"
FIG_DIR = BASE / "result/figures"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def manual_rnn_forward(x, h0, W_ih, W_hh, b_ih, b_hh):
    """Forward pass of a single-layer tanh RNN.

    Args:
        x:    [B, T, D]
        h0:   [B, H]
        W_ih: [H, D]
        W_hh: [H, H]
        b_ih: [H]
        b_hh: [H]
    Returns:
        hs:   [B, T, H]  hidden states at t=1..T
        cache: tuple needed for manual BPTT
    """
    B, T, _ = x.shape
    H = h0.shape[1]
    hs = torch.empty((B, T, H), dtype=x.dtype, device=x.device)
    h_prevs = []
    h_prev = h0
    for t in range(T):
        h_prevs.append(h_prev)
        pre = x[:, t, :] @ W_ih.t() + h_prev @ W_hh.t() + b_ih + b_hh
        h_curr = torch.tanh(pre)
        hs[:, t, :] = h_curr
        h_prev = h_curr
    return hs, (x, h_prevs, hs, W_ih, W_hh)


def manual_rnn_bptt(grad_hs, cache):
    """Manual Backpropagation Through Time (BPTT) with cross-step gradient accumulation.

    For loss L = sum(grad_hs * hs), accumulates gradients into W_ih, W_hh, b_ih, b_hh, x, and h0.
    """
    x, h_prevs, hs, W_ih, W_hh = cache
    _, T, _ = x.shape

    dW_ih = torch.zeros_like(W_ih)
    dW_hh = torch.zeros_like(W_hh)
    db_ih = torch.zeros(W_ih.shape[0], dtype=x.dtype, device=x.device)
    db_hh = torch.zeros(W_hh.shape[0], dtype=x.dtype, device=x.device)
    dx = torch.zeros_like(x)
    dh_next = torch.zeros_like(h_prevs[0])

    per_step_dh_norms = []
    for t in range(T - 1, -1, -1):
        dh_total = grad_hs[:, t, :] + dh_next
        h_t = hs[:, t, :]
        # tanh'(pre) = 1 - tanh(pre)^2 = 1 - h_t^2
        d_pre = dh_total * (1.0 - h_t * h_t)

        dW_ih = dW_ih + d_pre.t() @ x[:, t, :]
        dW_hh = dW_hh + d_pre.t() @ h_prevs[t]
        db_ih = db_ih + d_pre.sum(dim=0)
        db_hh = db_hh + d_pre.sum(dim=0)
        dx[:, t, :] = d_pre @ W_ih
        dh_next = d_pre @ W_hh
        per_step_dh_norms.append(float(dh_next.norm().item()))

    per_step_dh_norms.reverse()
    dh0 = dh_next
    return {
        "dx": dx,
        "dh0": dh0,
        "dW_ih": dW_ih,
        "dW_hh": dW_hh,
        "db_ih": db_ih,
        "db_hh": db_hh,
        "per_step_dh_norms": per_step_dh_norms,
    }


def verify_dtype(dtype_name: str, dtype: torch.dtype, B=4, T=12, D=8, H=16, seed=42):
    torch.manual_seed(seed)
    rnn = nn.RNN(input_size=D, hidden_size=H, num_layers=1, nonlinearity="tanh", batch_first=True, dtype=dtype)
    x = torch.randn(B, T, D, dtype=dtype, requires_grad=True)
    h0 = torch.randn(1, B, H, dtype=dtype, requires_grad=True)
    upstream = torch.randn(B, T, H, dtype=dtype)

    # Framework forward & backward
    out_pt, _ = rnn(x, h0)
    loss_pt = (out_pt * upstream).sum()
    loss_pt.backward()

    # Manual forward & BPTT (detached tensors, zero autograd)
    with torch.no_grad():
        hs_man, cache = manual_rnn_forward(
            x.detach(),
            h0.detach()[0],
            rnn.weight_ih_l0.detach(),
            rnn.weight_hh_l0.detach(),
            rnn.bias_ih_l0.detach(),
            rnn.bias_hh_l0.detach(),
        )
        grads_man = manual_rnn_bptt(upstream.detach(), cache)

        errs = {
            "hidden_states_max_abs_err": float((hs_man - out_pt.detach()).abs().max().item()),
            "dW_ih_max_abs_err": float((grads_man["dW_ih"] - rnn.weight_ih_l0.grad).abs().max().item()),
            "dW_hh_max_abs_err": float((grads_man["dW_hh"] - rnn.weight_hh_l0.grad).abs().max().item()),
            "db_ih_max_abs_err": float((grads_man["db_ih"] - rnn.bias_ih_l0.grad).abs().max().item()),
            "db_hh_max_abs_err": float((grads_man["db_hh"] - rnn.bias_hh_l0.grad).abs().max().item()),
            "dx_max_abs_err": float((grads_man["dx"] - x.grad).abs().max().item()),
            "dh0_max_abs_err": float((grads_man["dh0"] - h0.grad[0]).abs().max().item()),
        }
        # Per-step hidden state max error
        step_h_errs = [
            float((hs_man[:, t, :] - out_pt.detach()[:, t, :]).abs().max().item())
            for t in range(T)
        ]

    # Also numerical central-difference check for a random subset of W_hh entries (float64)
    num_grad_max_err = None
    if dtype == torch.float64:
        eps = 1e-6
        with torch.no_grad():
            W_hh_base = rnn.weight_hh_l0.detach().clone()
            max_diff = 0.0
            for r in range(min(4, H)):
                for c in range(min(4, H)):
                    W_p = W_hh_base.clone()
                    W_p[r, c] += eps
                    hp, _ = manual_rnn_forward(x.detach(), h0.detach()[0], rnn.weight_ih_l0.detach(), W_p, rnn.bias_ih_l0.detach(), rnn.bias_hh_l0.detach())
                    lp = (hp * upstream.detach()).sum()

                    W_m = W_hh_base.clone()
                    W_m[r, c] -= eps
                    hm, _ = manual_rnn_forward(x.detach(), h0.detach()[0], rnn.weight_ih_l0.detach(), W_m, rnn.bias_ih_l0.detach(), rnn.bias_hh_l0.detach())
                    lm = (hm * upstream.detach()).sum()

                    ng = float(((lp - lm) / (2.0 * eps)).item())
                    ag = float(grads_man["dW_hh"][r, c].item())
                    max_diff = max(max_diff, abs(ng - ag))
            num_grad_max_err = max_diff

    return {
        "dtype": dtype_name,
        "shape": {"B": B, "T": T, "D": D, "H": H},
        "max_abs_errors": errs,
        "overall_max_err": max(errs.values()),
        "step_hidden_max_err": step_h_errs,
        "numerical_grad_W_hh_max_err": num_grad_max_err,
    }


def measure_gradient_decay():
    """Measure ||dh_0|| / ||dL/dh_T|| across sequence lengths T for trained RNN vs LSTM."""
    rnn_ckpt = torch.load(CKPT_DIR / "rnn_best.pt", map_location="cpu", weights_only=False)
    lstm_ckpt = torch.load(CKPT_DIR / "lstm_best.pt", map_location="cpu", weights_only=False)

    embed_dim = rnn_ckpt["embed_dim"]
    hidden_dim = rnn_ckpt["hidden_dim"]

    rnn = nn.RNN(embed_dim, hidden_dim, num_layers=1, nonlinearity="tanh", batch_first=True)
    rnn.weight_ih_l0.data.copy_(rnn_ckpt["model_state"]["rnn.weight_ih_l0"])
    rnn.weight_hh_l0.data.copy_(rnn_ckpt["model_state"]["rnn.weight_hh_l0"])
    rnn.bias_ih_l0.data.copy_(rnn_ckpt["model_state"]["rnn.bias_ih_l0"])
    rnn.bias_hh_l0.data.copy_(rnn_ckpt["model_state"]["rnn.bias_hh_l0"])

    lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=1, batch_first=True)
    lstm.weight_ih_l0.data.copy_(lstm_ckpt["model_state"]["lstm.weight_ih_l0"])
    lstm.weight_hh_l0.data.copy_(lstm_ckpt["model_state"]["lstm.weight_hh_l0"])
    lstm.bias_ih_l0.data.copy_(lstm_ckpt["model_state"]["lstm.bias_ih_l0"])
    lstm.bias_hh_l0.data.copy_(lstm_ckpt["model_state"]["lstm.bias_hh_l0"])

    # Spectral radius / largest singular value of recurrent weight matrices
    rnn_whh_sv = float(torch.linalg.svdvals(rnn.weight_hh_l0.detach()).max().item())
    lstm_whh_sv = float(torch.linalg.svdvals(lstm.weight_hh_l0.detach()).max().item())

    lengths = [5, 10, 15, 20, 25, 30, 40, 50]
    results = []
    torch.manual_seed(123)
    B = 16
    base_x = torch.randn(B, max(lengths), embed_dim) * 0.5
    base_h0 = torch.randn(1, B, hidden_dim) * 0.3
    base_c0 = torch.randn(1, B, hidden_dim) * 0.3

    for T in lengths:
        # Vanilla RNN
        xr = base_x[:, :T, :].detach().clone()
        hr0 = base_h0.detach().clone().requires_grad_(True)
        out_r, _ = rnn(xr, hr0)
        # Unit-norm gradient injected strictly at the final step T
        loss_r = out_r[:, -1, :].sum()
        loss_r.backward()
        r_dh0_norm = float(hr0.grad.norm().item())

        # LSTM (compare both dh0 and dc0 norms)
        xl = base_x[:, :T, :].detach().clone()
        hl0 = base_h0.detach().clone().requires_grad_(True)
        cl0 = base_c0.detach().clone().requires_grad_(True)
        out_l, _ = lstm(xl, (hl0, cl0))
        loss_l = out_l[:, -1, :].sum()
        loss_l.backward()
        l_dh0_norm = float(hl0.grad.norm().item())
        l_dc0_norm = float(cl0.grad.norm().item())

        results.append({
            "T": T,
            "rnn_dh0_norm": r_dh0_norm,
            "lstm_dh0_norm": l_dh0_norm,
            "lstm_dc0_norm": l_dc0_norm,
        })

    # Normalize relative to T=5 for clean decay plot
    r0 = results[0]["rnn_dh0_norm"]
    l0_h = results[0]["lstm_dh0_norm"]
    l0_c = results[0]["lstm_dc0_norm"]
    for item in results:
        item["rnn_dh0_rel"] = item["rnn_dh0_norm"] / max(r0, 1e-30)
        item["lstm_dh0_rel"] = item["lstm_dh0_norm"] / max(l0_h, 1e-30)
        item["lstm_dc0_rel"] = item["lstm_dc0_norm"] / max(l0_c, 1e-30)

    # Plot decay curves
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=180)
    ts = [r["T"] for r in results]
    ax.semilogy(ts, [r["rnn_dh0_norm"] for r in results], marker="o", lw=2.0, color="#d35400", label="Vanilla RNN ||dL/dh0||")
    ax.semilogy(ts, [r["lstm_dh0_norm"] for r in results], marker="s", lw=2.0, color="#2980b9", label="LSTM ||dL/dh0||")
    ax.semilogy(ts, [r["lstm_dc0_norm"] for r in results], marker="^", lw=2.0, color="#27ae60", label="LSTM ||dL/dc0||")
    ax.set_title("Gradient Norm Backpropagated to Initial State (Trained Weights)", fontweight="bold")
    ax.set_xlabel("Sequence Length T (steps)")
    ax.set_ylabel("Gradient L2 Norm (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "gradient_decay_rnn_vs_lstm.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "rnn_weight_hh_max_singular_value": round(rnn_whh_sv, 4),
        "lstm_weight_hh_max_singular_value": round(lstm_whh_sv, 4),
        "decay_table": results,
    }


def main():
    f64 = verify_dtype("float64", torch.float64, B=4, T=12, D=8, H=16, seed=42)
    f32 = verify_dtype("float32", torch.float32, B=4, T=12, D=8, H=16, seed=42)
    decay = measure_gradient_decay()

    payload = {
        "verification_float64": f64,
        "verification_float32": f32,
        "gradient_decay_trained": decay,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("=== BPTT Verification (float64) ===")
    print(json.dumps(f64["max_abs_errors"], indent=2))
    print("Numerical grad W_hh max err:", f64["numerical_grad_W_hh_max_err"])
    print("\n=== BPTT Verification (float32) ===")
    print(json.dumps(f32["max_abs_errors"], indent=2))
    print("\n=== Gradient Decay (Trained Weights) ===")
    print("RNN W_hh max SV:", decay["rnn_weight_hh_max_singular_value"], "| LSTM W_hh max SV:", decay["lstm_weight_hh_max_singular_value"])
    for r in decay["decay_table"]:
        print(f"T={r['T']:2d} | RNN ||dh0||={r['rnn_dh0_norm']:.3e} | LSTM ||dh0||={r['lstm_dh0_norm']:.3e} | LSTM ||dc0||={r['lstm_dc0_norm']:.3e}")


if __name__ == "__main__":
    main()
