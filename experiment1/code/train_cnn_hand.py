"""纯 NumPy 手写 CNN 前向与反向传播实现，支持梯度核对（PyTorch + 数值梯度）与实际训练。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

import train_cnn

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = EXPERIMENT_DIR / "result" / "MANUAL_CNN"


class ManualConv2d:
    """纯 NumPy 实现的 2D 卷积层（基于滑动窗口展开与矩阵乘法）。"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True, seed=42):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        self.use_bias = bias

        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.W = rng.normal(0.0, scale, size=(out_channels, in_channels, kernel_size, kernel_size)).astype(np.float64)
        self.b = np.zeros(out_channels, dtype=np.float64) if bias else None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b) if bias else None
        self.cache = None

    def _im2col(self, x_pad):
        n, c, hp, wp = x_pad.shape
        oh = (hp - self.k) // self.stride + 1
        ow = (wp - self.k) // self.stride + 1
        windows = np.lib.stride_tricks.sliding_window_view(x_pad, (self.k, self.k), axis=(2, 3))
        windows = windows[:, :, :: self.stride, :: self.stride, :, :]  # (N, C, oh, ow, k, k)
        cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * oh * ow, c * self.k * self.k)
        return cols, oh, ow

    def forward(self, x: np.ndarray) -> np.ndarray:
        p = self.padding
        x_pad = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant") if p > 0 else x
        cols, oh, ow = self._im2col(x_pad)
        w_mat = self.W.reshape(self.out_channels, -1)  # (C_out, C_in*k*k)
        out = cols @ w_mat.T
        if self.use_bias:
            out = out + self.b
        out = out.reshape(x.shape[0], oh, ow, self.out_channels).transpose(0, 3, 1, 2)
        self.cache = (x.shape, x_pad.shape, cols, oh, ow)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x_shape, x_pad_shape, cols, oh, ow = self.cache
        n = x_shape[0]
        dout_flat = dout.transpose(0, 2, 3, 1).reshape(n * oh * ow, self.out_channels)

        self.dW = (dout_flat.T @ cols).reshape(self.W.shape)
        if self.use_bias:
            self.db = dout_flat.sum(axis=0)

        w_mat = self.W.reshape(self.out_channels, -1)
        dcols = dout_flat @ w_mat  # (N*oh*ow, C_in*k*k)
        dcols = dcols.reshape(n, oh, ow, self.in_channels, self.k, self.k).transpose(0, 3, 1, 2, 4, 5)

        dx_pad = np.zeros(x_pad_shape, dtype=np.float64)
        for kh in range(self.k):
            h_end = kh + self.stride * oh
            for kw in range(self.k):
                w_end = kw + self.stride * ow
                dx_pad[:, :, kh : h_end : self.stride, kw : w_end : self.stride] += dcols[:, :, :, :, kh, kw]

        p = self.padding
        return dx_pad[:, :, p : x_pad_shape[2] - p, p : x_pad_shape[3] - p] if p > 0 else dx_pad


class ManualReLU:
    """纯 NumPy 实现的 ReLU 激活层。"""

    def __init__(self):
        self.mask = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.mask = x > 0
        return np.where(self.mask, x, 0.0)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return np.where(self.mask, dout, 0.0)


class ManualMaxPool2d:
    """纯 NumPy 实现的 2×2 最大池化层（记录最大值索引并在反向传播精确路由梯度）。"""

    def __init__(self, kernel_size=2, stride=2):
        self.k = kernel_size
        self.stride = stride
        self.cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        oh = (h - self.k) // self.stride + 1
        ow = (w - self.k) // self.stride + 1
        windows = np.lib.stride_tricks.sliding_window_view(x, (self.k, self.k), axis=(2, 3))
        windows = windows[:, :, :: self.stride, :: self.stride, :, :]  # (N, C, oh, ow, k, k)
        flat = windows.reshape(n, c, oh, ow, self.k * self.k)
        argmax = flat.argmax(axis=-1)
        out = np.take_along_axis(flat, argmax[..., None], axis=-1)[..., 0]
        self.cache = (x.shape, oh, ow, argmax)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x_shape, oh, ow, argmax = self.cache
        n, c, _, _ = x_shape
        dflat = np.zeros((n, c, oh, ow, self.k * self.k), dtype=np.float64)
        np.put_along_axis(dflat, argmax[..., None], dout[..., None], axis=-1)
        dwin = dflat.reshape(n, c, oh, ow, self.k, self.k)

        dx = np.zeros(x_shape, dtype=np.float64)
        for kh in range(self.k):
            h_end = kh + self.stride * oh
            for kw in range(self.k):
                w_end = kw + self.stride * ow
                dx[:, :, kh : h_end : self.stride, kw : w_end : self.stride] += dwin[:, :, :, :, kh, kw]
        return dx


class ManualGlobalAvgPool2d:
    """纯 NumPy 实现的全局平均池化（等价于 AdaptiveAvgPool2d((1, 1)) + Flatten）。"""

    def __init__(self):
        self.x_shape = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x_shape = x.shape
        return x.mean(axis=(2, 3))

    def backward(self, dout: np.ndarray) -> np.ndarray:
        _, _, h, w = self.x_shape
        return np.broadcast_to(dout[:, :, None, None], self.x_shape) / (h * w)


class ManualLinear:
    """纯 NumPy 实现的全连接线性层。"""

    def __init__(self, in_features, out_features, seed=42):
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / in_features)
        self.W = rng.normal(0.0, scale, size=(out_features, in_features)).astype(np.float64)
        self.b = np.zeros(out_features, dtype=np.float64)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.W.T + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        self.dW = dout.T @ self.x
        self.db = dout.sum(axis=0)
        return dout @ self.W


def manual_cross_entropy(logits: np.ndarray, targets: np.ndarray):
    """数值稳定的交叉熵损失与梯度计算。"""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = float(-np.log(probs[np.arange(n), targets] + 1e-15).mean())
    dlogits = probs.copy()
    dlogits[np.arange(n), targets] -= 1.0
    dlogits /= n
    return loss, dlogits


class ManualCNN:
    """纯 NumPy 手写构建的紧凑型 CNN（Conv -> ReLU -> MaxPool -> Conv -> ReLU -> MaxPool -> GAP -> Linear）。"""

    def __init__(self, num_classes=20, c1=16, c2=32, seed=42):
        self.conv1 = ManualConv2d(1, c1, kernel_size=3, stride=1, padding=1, bias=True, seed=seed)
        self.relu1 = ManualReLU()
        self.pool1 = ManualMaxPool2d(kernel_size=2, stride=2)
        self.conv2 = ManualConv2d(c1, c2, kernel_size=3, stride=1, padding=1, bias=True, seed=seed + 1)
        self.relu2 = ManualReLU()
        self.pool2 = ManualMaxPool2d(kernel_size=2, stride=2)
        self.gap = ManualGlobalAvgPool2d()
        self.fc = ManualLinear(c2, num_classes, seed=seed + 2)
        self.layers = [self.conv1, self.relu1, self.pool1, self.conv2, self.relu2, self.pool2, self.gap, self.fc]

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dlogits: np.ndarray) -> np.ndarray:
        grad = dlogits
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def param_layers(self):
        return [("conv1", self.conv1), ("conv2", self.conv2), ("fc", self.fc)]


def numerical_gradient(fn, param: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """中心差分数值梯度。"""
    grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old = param[idx]
        param[idx] = old + eps
        pos = fn()
        param[idx] = old - eps
        neg = fn()
        param[idx] = old
        grad[idx] = (pos - neg) / (2.0 * eps)
        it.iternext()
    return grad


def verify_against_pytorch_and_numerical(out_dir: Path):
    """核对手写 Conv2d、MaxPool2d 与完整 ManualCNN 的前向输出及反向梯度。"""
    rng = np.random.default_rng(42)
    results = {}

    # 1. 单层 ManualConv2d 与 PyTorch + 数值梯度核对
    x_np = rng.normal(size=(2, 3, 8, 8))
    dout_conv = rng.normal(size=(2, 4, 8, 8))
    m_conv = ManualConv2d(3, 4, kernel_size=3, stride=1, padding=1, bias=True, seed=10)
    y_manual = m_conv.forward(x_np)
    dx_manual = m_conv.backward(dout_conv)

    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    w_t = torch.tensor(m_conv.W, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(m_conv.b, dtype=torch.float64, requires_grad=True)
    y_t = F.conv2d(x_t, w_t, b_t, stride=1, padding=1)
    y_t.backward(torch.tensor(dout_conv, dtype=torch.float64))

    num_dx_conv = numerical_gradient(lambda: float((m_conv.forward(x_np) * dout_conv).sum()), x_np)
    num_dw_conv = numerical_gradient(lambda: float((m_conv.forward(x_np) * dout_conv).sum()), m_conv.W)

    results["ManualConv2d"] = {
        "forward_max_abs_err_vs_pytorch": float(np.abs(y_manual - y_t.detach().numpy()).max()),
        "dX_max_abs_err_vs_pytorch": float(np.abs(dx_manual - x_t.grad.numpy()).max()),
        "dW_max_abs_err_vs_pytorch": float(np.abs(m_conv.dW - w_t.grad.numpy()).max()),
        "db_max_abs_err_vs_pytorch": float(np.abs(m_conv.db - b_t.grad.numpy()).max()),
        "dX_max_abs_err_vs_numerical": float(np.abs(dx_manual - num_dx_conv).max()),
        "dW_max_abs_err_vs_numerical": float(np.abs(m_conv.dW - num_dw_conv).max()),
    }

    # 2. 单层 ManualMaxPool2d 与 PyTorch + 数值梯度核对
    xp_np = rng.normal(size=(2, 3, 6, 6))
    dout_pool = rng.normal(size=(2, 3, 3, 3))
    m_pool = ManualMaxPool2d(kernel_size=2, stride=2)
    yp_manual = m_pool.forward(xp_np)
    dxp_manual = m_pool.backward(dout_pool)

    xp_t = torch.tensor(xp_np, dtype=torch.float64, requires_grad=True)
    yp_t = F.max_pool2d(xp_t, kernel_size=2, stride=2)
    yp_t.backward(torch.tensor(dout_pool, dtype=torch.float64))
    num_dx_pool = numerical_gradient(lambda: float((m_pool.forward(xp_np) * dout_pool).sum()), xp_np)

    results["ManualMaxPool2d"] = {
        "forward_max_abs_err_vs_pytorch": float(np.abs(yp_manual - yp_t.detach().numpy()).max()),
        "dX_max_abs_err_vs_pytorch": float(np.abs(dxp_manual - xp_t.grad.numpy()).max()),
        "dX_max_abs_err_vs_numerical": float(np.abs(dxp_manual - num_dx_pool).max()),
    }

    # 3. 完整端到端 ManualCNN 与 PyTorch 等价网络对比
    net = ManualCNN(num_classes=5, c1=4, c2=8, seed=7)
    img_np = rng.normal(size=(3, 1, 16, 16))
    y_targets = np.array([0, 2, 4], dtype=np.int64)
    logits_m = net.forward(img_np)
    loss_m, dlogits_m = manual_cross_entropy(logits_m, y_targets)
    dx_net = net.backward(dlogits_m)

    class TorchRefCNN(nn.Module):
        def __init__(self, m: ManualCNN):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 4, 3, padding=1, dtype=torch.float64)
            self.conv2 = nn.Conv2d(4, 8, 3, padding=1, dtype=torch.float64)
            self.fc = nn.Linear(8, 5, dtype=torch.float64)
            with torch.no_grad():
                self.conv1.weight.copy_(torch.from_numpy(m.conv1.W))
                self.conv1.bias.copy_(torch.from_numpy(m.conv1.b))
                self.conv2.weight.copy_(torch.from_numpy(m.conv2.W))
                self.conv2.bias.copy_(torch.from_numpy(m.conv2.b))
                self.fc.weight.copy_(torch.from_numpy(m.fc.W))
                self.fc.bias.copy_(torch.from_numpy(m.fc.b))

        def forward(self, x):
            x = F.max_pool2d(F.relu(self.conv1(x)), 2, 2)
            x = F.max_pool2d(F.relu(self.conv2(x)), 2, 2)
            x = x.mean(dim=(2, 3))
            return self.fc(x)

    ref = TorchRefCNN(net)
    img_t = torch.tensor(img_np, dtype=torch.float64, requires_grad=True)
    logits_t = ref(img_t)
    loss_t = F.cross_entropy(logits_t, torch.tensor(y_targets))
    loss_t.backward()

    results["ManualCNN_EndToEnd"] = {
        "loss_abs_err_vs_pytorch": float(abs(loss_m - float(loss_t.item()))),
        "logits_max_abs_err_vs_pytorch": float(np.abs(logits_m - logits_t.detach().numpy()).max()),
        "dX_max_abs_err_vs_pytorch": float(np.abs(dx_net - img_t.grad.numpy()).max()),
        "conv1_dW_max_abs_err": float(np.abs(net.conv1.dW - ref.conv1.weight.grad.numpy()).max()),
        "conv2_dW_max_abs_err": float(np.abs(net.conv2.dW - ref.conv2.weight.grad.numpy()).max()),
        "fc_dW_max_abs_err": float(np.abs(net.fc.dW - ref.fc.weight.grad.numpy()).max()),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "grad_check.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


def load_numpy_split(split_dir: Path, max_per_class=None, size=32):
    """读取图像并经 Letterbox 缩放为 numpy 数组，便于纯 NumPy 手写网络训练。"""
    lb = train_cnn.Letterbox(size)
    classes = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
    xs, ys = [], []
    for idx, cls_name in enumerate(classes):
        files = sorted((split_dir / cls_name).glob("*.png"))
        if max_per_class is not None:
            files = files[:max_per_class]
        for p in files:
            img = lb(Image.open(p).convert("L"))
            arr = (np.asarray(img, dtype=np.float64) / 255.0 - 0.5) / 0.5
            xs.append(arr[None, :, :])
            ys.append(idx)
    return np.stack(xs), np.array(ys, dtype=np.int64), classes


def train_manual_cnn(epochs=10, batch_size=64, lr=0.05, momentum=0.9, max_per_class=60, size=32, out_dir=DEFAULT_OUT_DIR):
    """使用纯 NumPy 手写前向/反向传播在真实 CASIA-HWDB1.1 20 类数据上训练并评估。"""
    x_tr, y_tr, classes = load_numpy_split(train_cnn.SPLIT_DIR / "train", max_per_class=max_per_class, size=size)
    x_va, y_va, _ = load_numpy_split(train_cnn.SPLIT_DIR / "val", max_per_class=None, size=size)
    x_te, y_te, _ = load_numpy_split(train_cnn.SPLIT_DIR / "test", max_per_class=None, size=size)

    model = ManualCNN(num_classes=len(classes), c1=16, c2=32, seed=42)
    vel = {}
    for name, layer in model.param_layers():
        vel[(name, "W")] = np.zeros_like(layer.W)
        if layer.b is not None:
            vel[(name, "b")] = np.zeros_like(layer.b)

    rng = np.random.default_rng(42)
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(x_tr))
        tr_loss, tr_correct = 0.0, 0
        for i in range(0, len(x_tr), batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_tr[idx], y_tr[idx]
            logits = model.forward(xb)
            loss, dlogits = manual_cross_entropy(logits, yb)
            model.backward(dlogits)
            tr_loss += loss * len(yb)
            tr_correct += int((logits.argmax(axis=1) == yb).sum())

            for name, layer in model.param_layers():
                vel[(name, "W")] = momentum * vel[(name, "W")] - lr * layer.dW
                layer.W += vel[(name, "W")]
                if layer.b is not None:
                    vel[(name, "b")] = momentum * vel[(name, "b")] - lr * layer.db
                    layer.b += vel[(name, "b")]

        va_logits = model.forward(x_va)
        va_acc = float((va_logits.argmax(axis=1) == y_va).mean())
        print(f"[ManualCNN] Epoch {epoch:02d}/{epochs} train_acc={tr_correct/len(x_tr):.2%} val_acc={va_acc:.2%}", flush=True)

    te_logits = model.forward(x_te)
    te_acc = float((te_logits.argmax(axis=1) == y_te).mean())
    wall = perf_counter() - started
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "train_samples": len(x_tr),
        "val_samples": len(x_va),
        "test_samples": len(x_te),
        "epochs": epochs,
        "test_accuracy": te_acc,
        "wall_seconds": wall,
    }
    (out_dir / "manual_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Done] ManualCNN test_acc={te_acc:.2%}, wall={wall:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("verify", "train", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max-per-class", type=int, default=80)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    if args.mode in ("verify", "both"):
        verify_against_pytorch_and_numerical(args.output_dir)
    if args.mode in ("train", "both"):
        train_manual_cnn(epochs=args.epochs, max_per_class=args.max_per_class, out_dir=args.output_dir)


if __name__ == "__main__":
    main()
