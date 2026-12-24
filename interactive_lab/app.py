"""Real PyTorch Forward-Hook Backend for CVDL Interactive Labs (Exp 1 & Exp 2).

Run locally:
    python interactive_lab/app.py
Then open:
    http://127.0.0.1:8000/
"""
from __future__ import annotations

import base64
import io
import json
import sys
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

LAB_DIR = Path(__file__).resolve().parent
ROOT = LAB_DIR.parent
STATIC_DIR = LAB_DIR / "static"

E1_CODE = ROOT / "final" / "实验1" / "code"
E1_RES = ROOT / "final" / "实验1" / "result" / "remote_pubonly" / "result"
E1_HW = ROOT / "final" / "实验1" / "dataset" / "handwritten"
E1_GRAD = ROOT / "experiment1" / "result" / "MANUAL_CNN" / "grad_check.json"

E2_CODE = ROOT / "final" / "实验2" / "code"
E2_RES = ROOT / "final" / "实验2" / "result"
E2_OWN = ROOT / "final" / "实验2" / "dataset" / "own"

sys.path.insert(0, str(E1_CODE))
sys.path.insert(0, str(E2_CODE))
from train_full import BasicCNN, SmallResNet, DSCNN  # noqa: E402
from models import build_model as build_caption_model  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_SESSIONS = 12

app = FastAPI(title="CVDL2026 Interactive Neural Network Lab")

# Lazy-loaded models & caches
_E1_MODELS: Dict[str, nn.Module] = {}
_E1_CLASSES: List[str] = []
_E1_C2I: Dict[str, int] = {}
_E1_SAMPLES: List[dict] = []
_E1_CACHE: OrderedDict = OrderedDict()

_E2_ENC: Optional[nn.Module] = None
_E2_RNN: Optional[nn.Module] = None
_E2_LSTM: Optional[nn.Module] = None
_E2_ITOS: List[str] = []
_E2_OWN_META: List[dict] = []
_E2_EVAL: dict = {}
_E2_CACHE: OrderedDict = OrderedDict()


def _put_cache(cache: OrderedDict, sid: str, payload: dict):
    cache[sid] = payload
    cache.move_to_end(sid)
    while len(cache) > MAX_SESSIONS:
        cache.popitem(last=False)


def _tensor_stats(t: torch.Tensor) -> dict:
    a = t.detach().float().cpu().numpy()
    return {
        "min": round(float(a.min()), 5),
        "max": round(float(a.max()), 5),
        "mean": round(float(a.mean()), 5),
        "std": round(float(a.std()), 5),
    }


def _array_to_png_b64(arr2d: np.ndarray, colormap: str = "heat", size: int = 0) -> str:
    a = np.asarray(arr2d, dtype=np.float32)
    mn, mx = float(a.min()), float(a.max())
    if mx - mn < 1e-8:
        norm = np.zeros_like(a)
    else:
        norm = (a - mn) / (mx - mn)

    if colormap == "gray":
        rgb = np.stack([norm, norm, norm], axis=-1)
    elif colormap == "div":
        # Centered diverging blue -> white -> red
        m = max(abs(mn), abs(mx), 1e-6)
        t = np.clip(a / m, -1.0, 1.0)
        r = np.where(t >= 0, 1.0, 1.0 + t * 0.78)
        g = 1.0 - np.abs(t) * 0.75
        b = np.where(t >= 0, 1.0 - t * 0.78, 1.0)
        rgb = np.stack([r, g, b], axis=-1)
    else:
        # Clean scientific heatmap: dark slate -> blue -> cyan -> amber
        r = np.clip(1.6 * norm - 0.35, 0, 1) * 0.92 + 0.06
        g = np.clip(1.5 * np.minimum(norm, 1.0 - norm * 0.35) + 0.12, 0, 1) * 0.88 + 0.08
        b = np.clip(1.0 - 1.35 * norm, 0, 1) * 0.72 + 0.18
        rgb = np.stack([r, g, b], axis=-1)

    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), mode="RGB")
    if size > 0:
        img = img.resize((size, size), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _vector_to_strip_b64(vec: np.ndarray, height: int = 24, sigmoid: bool = False) -> str:
    v = np.asarray(vec, dtype=np.float32).reshape(1, -1)
    if sigmoid:
        t = np.clip(v, 0, 1)
        # White -> Blue (0 = low, 1 = high)
        r = 1.0 - t * 0.88
        g = 1.0 - t * 0.65
        b = 1.0 - t * 0.12
    else:
        m = max(float(np.max(np.abs(v))), 1e-6)
        t = np.clip(v / m, -1.0, 1.0)
        r = np.where(t >= 0, 1.0, 1.0 + t * 0.78)
        g = 1.0 - np.abs(t) * 0.72
        b = np.where(t >= 0, 1.0 - t * 0.78, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.repeat(rgb, height, axis=0)
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# =====================================================================
# Experiment 1: Handwritten Chinese Character Recognition (REAL HOOKS)
# =====================================================================

def _load_e1():
    global _E1_CLASSES, _E1_C2I, _E1_SAMPLES
    if _E1_MODELS:
        return
    cls_map = {"basic": BasicCNN, "resnet": SmallResNet, "dscnn": DSCNN}
    for name, mcls in cls_map.items():
        run = sorted((E1_RES / name).iterdir())[-1]
        ckpt = torch.load(run / name / "best.pt", map_location="cpu", weights_only=True)
        if not _E1_C2I:
            _E1_C2I = ckpt["class_to_idx"]
            _E1_CLASSES = [""] * len(_E1_C2I)
            for ch, idx in _E1_C2I.items():
                _E1_CLASSES[idx] = ch
        m = mcls(len(_E1_C2I))
        m.load_state_dict(ckpt["model_state_dict"])
        m.to(DEVICE).eval()
        _E1_MODELS[name] = m

    # Curated + quick test samples from real handwritten test/val
    _E1_SAMPLES = []
    picks = ["铁", "路", "运", "输", "车", "站", "中", "国", "人", "工", "优", "化", "一", "升", "出", "到"]
    for sp in ("test", "validation"):
        base = E1_HW / sp / "characters"
        if not base.is_dir():
            continue
        for ch in picks:
            ldir = base / ch
            if ldir.is_dir():
                files = sorted(p for p in ldir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
                if files and not any(s["label"] == ch for s in _E1_SAMPLES):
                    _E1_SAMPLES.append({
                        "id": f"{sp}_{ch}_{files[0].name}",
                        "label": ch,
                        "split": "test" if sp == "test" else "val",
                        "path": str(files[0]),
                    })


E1_LAYER_SPECS = {
    "basic": [
        {"id": "block1_c1", "name": "Conv1 (3×3, 1→32)", "kernel": "3×3", "stride": 1, "padding": 1, "act": "ReLU", "math": "Y(i,j) = ReLU(BN(ΣΣ X(i+m,j+n)·K(m,n)))\nInput: 1×64×64 → Output: 32×64×64"},
        {"id": "block1_p", "name": "ConvBlock 1 + MaxPool2d", "kernel": "3×3×2 + Pool 2×2", "stride": "1 / 2", "padding": 1, "act": "ReLU", "math": "2×(Conv3×3+BN+ReLU) → MaxPool2×2(s=2)\nInput: 1×64×64 → Output: 32×32×32"},
        {"id": "block2_c1", "name": "Conv3 (3×3, 32→64)", "kernel": "3×3", "stride": 1, "padding": 1, "act": "ReLU", "math": "Y(i,j) = ReLU(BN(ΣΣ X(i+m,j+n)·K(m,n)))\nInput: 32×32×32 → Output: 64×32×32"},
        {"id": "block2_p", "name": "ConvBlock 2 + MaxPool2d", "kernel": "3×3×2 + Pool 2×2", "stride": "1 / 2", "padding": 1, "act": "ReLU", "math": "2×(Conv3×3+BN+ReLU) → MaxPool2×2(s=2)\nInput: 32×32×32 → Output: 64×16×16"},
        {"id": "block3_c1", "name": "Conv5 (3×3, 64→128)", "kernel": "3×3", "stride": 1, "padding": 1, "act": "ReLU", "math": "Y(i,j) = ReLU(BN(ΣΣ X(i+m,j+n)·K(m,n)))\nInput: 64×16×16 → Output: 128×16×16"},
        {"id": "block3_p", "name": "ConvBlock 3 + MaxPool2d", "kernel": "3×3×2 + Pool 2×2", "stride": "1 / 2", "padding": 1, "act": "ReLU", "math": "2×(Conv3×3+BN+ReLU) → MaxPool2×2(s=2)\nInput: 64×16×16 → Output: 128×8×8"},
    ],
    "resnet": [
        {"id": "stem", "name": "Stem (Conv 3×3 + BN + ReLU)", "kernel": "3×3", "stride": 1, "padding": 1, "act": "ReLU", "math": "Stem: Conv3×3(1→32)+BN+ReLU\nInput: 1×64×64 → Output: 32×64×64"},
        {"id": "res1", "name": "Stage 1: Residual(32→32, s=2) ×2", "kernel": "3×3 + AvgPool+1×1", "stride": "2 / 1", "padding": 1, "act": "ReLU", "math": "Output = ReLU(Main(x) + Shortcut(x))\nDownsample Shortcut: AvgPool2×2 + Conv1×1 + BN\nOutput: 32×32×32"},
        {"id": "res2", "name": "Stage 2: Residual(32→64, s=2) ×2", "kernel": "3×3 + AvgPool+1×1", "stride": "2 / 1", "padding": 1, "act": "ReLU", "math": "Output = ReLU(Main(x) + Shortcut(x))\nDownsample Shortcut: AvgPool2×2 + Conv1×1 + BN\nOutput: 64×16×16"},
        {"id": "res3", "name": "Stage 3: Residual(64→128, s=2) ×2", "kernel": "3×3 + AvgPool+1×1", "stride": "2 / 1", "padding": 1, "act": "ReLU", "math": "Output = ReLU(Main(x) + Shortcut(x))\nDownsample Shortcut: AvgPool2×2 + Conv1×1 + BN\nOutput: 128×8×8"},
    ],
    "dscnn": [
        {"id": "ds1_dw", "name": "Block 1 · Depthwise 3×3 (32ch)", "kernel": "3×3 (groups=32)", "stride": 1, "padding": 1, "act": "ReLU", "math": "Params(Std): 3²×32×32 = 9,216\nParams(DS):  3²×32 + 32×32 = 1,312 (不含 BN/Bias)\nOutput: 32×64×64"},
        {"id": "ds1_pw", "name": "Block 1 · Pointwise 1×1 (32→32)", "kernel": "1×1", "stride": 1, "padding": 0, "act": "ReLU", "math": "逐点跨通道融合: Y(c,i,j) = Σ_k W(c,k)·X(k,i,j)\nOutput: 32×64×64"},
        {"id": "ds1_out", "name": "Block 1 · Output + MaxPool", "kernel": "Pool 2×2", "stride": 2, "padding": 0, "act": "ReLU", "math": "MaxPool2×2(s=2): 32×64×64 → 32×32×32"},
        {"id": "ds2_out", "name": "Block 2 · SepConv + MaxPool", "kernel": "3×3 + DW + PW + Pool", "stride": "1 / 2", "padding": 1, "act": "ReLU", "math": "Params(Std 64→64): 36,864\nParams(DS 64→64):  4,672 (不含 BN/Bias)\nOutput: 64×16×16"},
        {"id": "ds3_out", "name": "Block 3 · SepConv + MaxPool", "kernel": "3×3 + DW + PW + Pool", "stride": "1 / 2", "padding": 1, "act": "ReLU", "math": "Params(Std 128→128): 147,456\nParams(DS 128→128):  18,432 (不含 BN/Bias)\nOutput: 128×8×8"},
    ],
}


def _e1_preprocess(pil_img: Image.Image):
    orig = pil_img.convert("RGB")
    gray = pil_img.convert("L")
    lb = ImageOps.contain(gray, (64, 64))
    canvas = Image.new("L", (64, 64), 255)
    canvas.paste(lb, ((64 - lb.width) // 2, (64 - lb.height) // 2))
    arr01 = np.asarray(canvas, dtype=np.float32) / 255.0
    norm = (arr01 - 0.5) / 0.5
    tensor = torch.from_numpy(norm)[None, None, :, :].to(DEVICE)

    # Visualization thumbnails
    norm_vis = Image.fromarray((np.clip((norm + 1) * 0.5, 0, 1) * 255).astype(np.uint8), mode="L")
    prep = [
        {"stage": "Original Image", "shape": f"{orig.width}×{orig.height}×3", "range": "[0, 255]", "img": _pil_to_b64(orig.resize((128, 128)))},
        {"stage": "Grayscale Image", "shape": f"{gray.width}×{gray.height}×1", "range": "[0, 255]", "img": _pil_to_b64(gray.resize((128, 128)))},
        {"stage": "Letterbox 64×64", "shape": "64×64×1", "range": "[0, 255]", "img": _pil_to_b64(canvas)},
        {"stage": "Normalized Tensor", "shape": "1×1×64×64", "range": f"[{norm.min():.2f}, {norm.max():.2f}]", "img": _pil_to_b64(norm_vis)},
    ]
    return tensor, prep


def _run_e1_with_hooks(model_name: str, x: torch.Tensor):
    model = _E1_MODELS[model_name]
    raw_maps: Dict[str, torch.Tensor] = {}
    act_maps: Dict[str, torch.Tensor] = {}
    res_blocks: Dict[str, dict] = {}
    ds_blocks: Dict[str, dict] = {}
    handles = []

    def hook_raw(key):
        def fn(_, __, out):
            raw_maps[key] = out.detach().cpu()
        return fn

    def hook_act(key):
        def fn(_, __, out):
            act_maps[key] = out.detach().cpu()
        return fn

    t0 = time.perf_counter()
    with torch.inference_mode():
        if model_name == "basic":
            b1, b2, b3 = model.features[0], model.features[1], model.features[2]
            handles += [
                b1[1].register_forward_hook(hook_raw("block1_c1")),
                b1[2].register_forward_hook(hook_act("block1_c1")),
                b1[4].register_forward_hook(hook_raw("block1_p")),
                b1[6].register_forward_hook(hook_act("block1_p")),
                b2[1].register_forward_hook(hook_raw("block2_c1")),
                b2[2].register_forward_hook(hook_act("block2_c1")),
                b2[4].register_forward_hook(hook_raw("block2_p")),
                b2[6].register_forward_hook(hook_act("block2_p")),
                b3[1].register_forward_hook(hook_raw("block3_c1")),
                b3[2].register_forward_hook(hook_act("block3_c1")),
                b3[4].register_forward_hook(hook_raw("block3_p")),
                b3[6].register_forward_hook(hook_act("block3_p")),
            ]
            logits = model(x)
        elif model_name == "resnet":
            handles += [
                model.stem[1].register_forward_hook(hook_raw("stem")),
                model.stem[2].register_forward_hook(hook_act("stem")),
                model.features[1].register_forward_hook(hook_act("res1")),
                model.features[3].register_forward_hook(hook_act("res2")),
                model.features[5].register_forward_hook(hook_act("res3")),
            ]
            logits = model(x)
            # Also explicitly capture residual branch decomposition for blocks 0, 2, 4 (downsampling blocks!)
            h = model.stem(x)
            for idx, bname in ((0, "block1"), (2, "block2"), (4, "block3")):
                blk = model.features[idx]
                main_out = blk.body(h)
                sc_out = blk.shortcut(h)
                sum_out = main_out + sc_out
                out = blk.relu(sum_out)
                res_blocks[bname] = {
                    "input": h.detach().cpu(),
                    "main": main_out.detach().cpu(),
                    "shortcut": sc_out.detach().cpu(),
                    "sum": sum_out.detach().cpu(),
                    "out": out.detach().cpu(),
                    "has_projection": not isinstance(blk.shortcut, nn.Identity),
                }
                h = model.features[idx + 1](out)
            raw_maps["res1"] = res_blocks["block1"]["sum"]
            raw_maps["res2"] = res_blocks["block2"]["sum"]
            raw_maps["res3"] = res_blocks["block3"]["sum"]
        else:  # dscnn
            b1, b2, b3 = model.features[0], model.features[1], model.features[2]
            handles += [
                b1[4].register_forward_hook(hook_raw("ds1_dw")),
                b1[5].register_forward_hook(hook_act("ds1_dw")),
                b1[7].register_forward_hook(hook_raw("ds1_pw")),
                b1[8].register_forward_hook(hook_act("ds1_pw")),
                b1[9].register_forward_hook(hook_act("ds1_out")),
                b2[9].register_forward_hook(hook_act("ds2_out")),
                b3[9].register_forward_hook(hook_act("ds3_out")),
            ]
            logits = model(x)
            # Capture explicit per-block DW/PW breakdown
            h = x
            for bi, blk in enumerate((b1, b2, b3), 1):
                std_out = blk[2](blk[1](blk[0](h)))
                dw_out = blk[5](blk[4](blk[3](std_out)))
                pw_out = blk[8](blk[7](blk[6](dw_out)))
                pool_out = blk[9](pw_out)
                ci = std_out.shape[1]
                ds_blocks[f"block{bi}"] = {
                    "std_out": std_out.detach().cpu(),
                    "dw_out": dw_out.detach().cpu(),
                    "pw_out": pw_out.detach().cpu(),
                    "out": pool_out.detach().cpu(),
                    "channels": int(ci),
                    "std_params": 9 * ci * ci,
                    "ds_params": 9 * ci + ci * ci,
                }
                h = pool_out
    for h in handles:
        h.remove()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    probs = torch.softmax(logits[0].float().cpu(), dim=0)
    top_vals, top_idxs = torch.topk(probs, 10)
    top10 = [
        {"rank": r + 1, "idx": int(i), "char": _E1_CLASSES[int(i)], "prob": round(float(v), 5), "logit": round(float(logits[0, int(i)].cpu()), 3)}
        for r, (v, i) in enumerate(zip(top_vals.tolist(), top_idxs.tolist()))
    ]
    return {
        "raw": raw_maps,
        "act": act_maps,
        "res_blocks": res_blocks,
        "ds_blocks": ds_blocks,
        "top10": top10,
        "latency_ms": round(dt_ms, 2),
        "params": int(sum(p.numel() for p in model.parameters())),
    }


@app.get("/api/exp1/meta")
def exp1_meta():
    _load_e1()
    return {
        "device": str(DEVICE),
        "num_classes": len(_E1_CLASSES),
        "input_shape": [1, 1, 64, 64],
        "layers": E1_LAYER_SPECS,
        "params": {k: int(sum(p.numel() for p in m.parameters())) for k, m in _E1_MODELS.items()},
        "samples": [{"id": s["id"], "label": s["label"], "split": s["split"]} for s in _E1_SAMPLES],
    }


@app.post("/api/exp1/infer")
async def exp1_infer(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
):
    _load_e1()
    gt_label = None
    if file is not None:
        raw = await file.read()
        pil_img = Image.open(io.BytesIO(raw))
    elif sample_id:
        match = next((s for s in _E1_SAMPLES if s["id"] == sample_id), None)
        if not match:
            raise HTTPException(404, "Sample not found")
        pil_img = Image.open(match["path"])
        gt_label = match["label"]
    else:
        raise HTTPException(400, "Provide file or sample_id")

    x, prep = _e1_preprocess(pil_img)
    results = {name: _run_e1_with_hooks(name, x) for name in ("basic", "resnet", "dscnn")}

    sid = uuid.uuid4().hex[:12]
    _put_cache(_E1_CACHE, sid, {"results": results, "gt": gt_label})

    summary = {}
    for name, res in results.items():
        summary[name] = {
            "params": res["params"],
            "latency_ms": res["latency_ms"],
            "top10": res["top10"],
            "predicted": res["top10"][0]["char"],
            "confidence": res["top10"][0]["prob"],
            "correct": (res["top10"][0]["char"] == gt_label) if gt_label else None,
        }
    return {"session_id": sid, "gt_label": gt_label, "preprocessing": prep, "models": summary}


@app.get("/api/exp1/layer")
def exp1_layer(
    sid: str = Query(...),
    model: str = Query("basic"),
    layer: str = Query(...),
    mode: str = Query("activated"),
    ch: int = Query(0),
    top_k: int = Query(16),
):
    entry = _E1_CACHE.get(sid)
    if not entry:
        raise HTTPException(404, "Session expired; please re-run inference.")
    res = entry["results"].get(model)
    if not res:
        raise HTTPException(400, "Invalid model")
    bank = res["raw"] if (mode == "raw" and layer in res["raw"]) else res["act"]
    t = bank.get(layer)
    if t is None:
        raise HTTPException(404, f"Layer {layer} not found")
    arr = t[0].numpy()  # [C, H, W]
    c_count, h, w = arr.shape
    ch = max(0, min(c_count - 1, ch))
    mean_abs = np.mean(np.abs(arr), axis=(1, 2))
    top_idxs = np.argsort(-mean_abs)[: min(top_k, c_count)].tolist()

    thumbs = [
        {"ch": int(i), "score": round(float(mean_abs[i]), 3), "img": _array_to_png_b64(arr[i], "heat", size=64)}
        for i in top_idxs
    ]
    spec = next((sp for sp in E1_LAYER_SPECS[model] if sp["id"] == layer), {})
    return {
        "layer": layer,
        "mode_used": "raw" if (mode == "raw" and layer in res["raw"]) else "activated",
        "has_raw": layer in res["raw"],
        "shape": [1, int(c_count), int(h), int(w)],
        "stats": _tensor_stats(t),
        "selected_ch": ch,
        "selected_stats": _tensor_stats(t[0, ch]),
        "selected_img": _array_to_png_b64(arr[ch], "heat", size=224),
        "selected_gray": _array_to_png_b64(arr[ch], "gray", size=224),
        "thumbs": thumbs,
        "spec": spec,
    }


@app.get("/api/exp1/resnet_block")
def exp1_resnet_block(sid: str = Query(...), block: str = Query("block1"), ch: int = Query(0)):
    entry = _E1_CACHE.get(sid)
    if not entry:
        raise HTTPException(404, "Session expired")
    blk = entry["results"]["resnet"]["res_blocks"].get(block)
    if not blk:
        raise HTTPException(404, "Block not found")
    c_count = blk["out"].shape[1]
    ch = max(0, min(c_count - 1, ch))
    out = {}
    for k in ("main", "shortcut", "sum", "out"):
        arr = blk[k][0, ch].numpy()
        out[k] = {
            "shape": list(blk[k].shape),
            "stats": _tensor_stats(blk[k]),
            "img": _array_to_png_b64(arr, "heat", size=140),
        }
    return {"block": block, "ch": ch, "channels": int(c_count), "has_projection": blk["has_projection"], "branches": out}


@app.get("/api/exp1/dscnn_block")
def exp1_dscnn_block(sid: str = Query(...), block: str = Query("block1"), ch: int = Query(0)):
    entry = _E1_CACHE.get(sid)
    if not entry:
        raise HTTPException(404, "Session expired")
    blk = entry["results"]["dscnn"]["ds_blocks"].get(block)
    if not blk:
        raise HTTPException(404, "Block not found")
    c_count = blk["channels"]
    ch = max(0, min(c_count - 1, ch))
    stages = {}
    for k in ("std_out", "dw_out", "pw_out", "out"):
        arr = blk[k][0, ch].numpy()
        stages[k] = {
            "shape": list(blk[k].shape),
            "stats": _tensor_stats(blk[k]),
            "img": _array_to_png_b64(arr, "heat", size=140),
        }
    return {
        "block": block,
        "ch": ch,
        "channels": c_count,
        "std_params": blk["std_params"],
        "ds_params": blk["ds_params"],
        "stages": stages,
    }


@app.get("/api/exp1/grad_verify")
def exp1_grad_verify():
    if E1_GRAD.exists():
        return json.loads(E1_GRAD.read_text(encoding="utf-8"))
    return {"error": "grad_check.json not found"}


# =====================================================================
# Experiment 2: Image Captioning (REAL ResNet50 Hooks + REAL LSTM Gates)
# =====================================================================

E2_ENC_SPECS = [
    {"id": "conv1", "name": "Conv1 (7×7, 3→64, s=2)", "kernel": "7×7", "stride": 2, "padding": 3, "act": "ReLU", "math": "Conv7×7(3→64, s=2, p=3) + BN + ReLU\nInput: 3×224×224 → Output: 64×112×112"},
    {"id": "maxpool", "name": "MaxPool (3×3, s=2)", "kernel": "3×3", "stride": 2, "padding": 1, "act": "—", "math": "MaxPool3×3(s=2, p=1)\nInput: 64×112×112 → Output: 64×56×56"},
    {"id": "layer1", "name": "Layer1 (3× Bottleneck, 256ch)", "kernel": "1×1 / 3×3 / 1×1", "stride": 1, "padding": 1, "act": "ReLU", "math": "3 个 Bottleneck 残差块\nOutput: 256×56×56"},
    {"id": "layer2", "name": "Layer2 (4× Bottleneck, 512ch)", "kernel": "1×1 / 3×3 / 1×1", "stride": 2, "padding": 1, "act": "ReLU", "math": "4 个 Bottleneck 残差块 (首块 s=2)\nOutput: 512×28×28"},
    {"id": "layer3", "name": "Layer3 (6× Bottleneck, 1024ch)", "kernel": "1×1 / 3×3 / 1×1", "stride": 2, "padding": 1, "act": "ReLU", "math": "6 个 Bottleneck 残差块 (首块 s=2)\nOutput: 1024×14×14"},
    {"id": "layer4", "name": "Layer4 (3× Bottleneck, 2048ch)", "kernel": "1×1 / 3×3 / 1×1", "stride": 2, "padding": 1, "act": "ReLU", "math": "3 个 Bottleneck 残差块 (首块 s=2)\nOutput: 2048×7×7"},
]


def _load_e2():
    global _E2_ENC, _E2_RNN, _E2_LSTM, _E2_ITOS, _E2_OWN_META, _E2_EVAL
    if _E2_ENC is not None:
        return
    vocab = json.loads((E2_RES / "data" / "vocab.json").read_text(encoding="utf-8"))
    _E2_ITOS = vocab["itos"]
    vsize = len(_E2_ITOS)

    net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    net.fc = nn.Identity()
    _E2_ENC = net.to(DEVICE).eval()

    rnn_ck = torch.load(E2_RES / "checkpoints" / "rnn_best.pt", map_location="cpu", weights_only=True)
    _E2_RNN = build_caption_model("rnn", vsize)
    _E2_RNN.load_state_dict(rnn_ck["model_state"])
    _E2_RNN.to(DEVICE).eval()

    lstm_ck = torch.load(E2_RES / "checkpoints" / "lstm_best.pt", map_location="cpu", weights_only=True)
    _E2_LSTM = build_caption_model("lstm", vsize)
    _E2_LSTM.load_state_dict(lstm_ck["model_state"])
    _E2_LSTM.to(DEVICE).eval()

    ob = json.loads((E2_RES / "own_and_beam_results.json").read_text(encoding="utf-8"))
    _E2_OWN_META = ob["own_captions"]
    _E2_EVAL = json.loads((E2_RES / "evaluation_results.json").read_text(encoding="utf-8"))


E2_TFM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _decode_rnn_full(feats: torch.Tensor, max_len: int = 24):
    steps = []
    with torch.inference_mode():
        h = _E2_RNN.init_hidden(feats)[0]  # [1, H]
        cur = torch.tensor([2], dtype=torch.long, device=DEVICE)
        w_ih = _E2_RNN.rnn.weight_ih_l0
        w_hh = _E2_RNN.rnn.weight_hh_l0
        b_ih = _E2_RNN.rnn.bias_ih_l0
        b_hh = _E2_RNN.rnn.bias_hh_l0
        for t in range(max_len):
            emb = _E2_RNN.embed(cur)  # [1, E]
            h_prev = h.clone()
            h = torch.tanh(emb @ w_ih.t() + b_ih + h_prev @ w_hh.t() + b_hh)
            logits = _E2_RNN.fc_out(h)[0]
            probs = torch.softmax(logits.float(), dim=0)
            nid = int(probs.argmax().item())
            steps.append({
                "t": t,
                "input_id": int(cur.item()),
                "input_tok": _E2_ITOS[int(cur.item())],
                "pred_id": nid,
                "pred_tok": _E2_ITOS[nid],
                "h_prev": h_prev[0].cpu().numpy(),
                "h_curr": h[0].cpu().numpy(),
                "logits": logits.cpu().numpy(),
                "probs": probs.cpu().numpy(),
            })
            if nid == 3:
                break
            cur = torch.tensor([nid], dtype=torch.long, device=DEVICE)
    return steps


def _decode_lstm_full(feats: torch.Tensor, max_len: int = 24):
    """Exact manual LSTM gate step matching nn.LSTM weights bit-for-bit."""
    steps = []
    with torch.inference_mode():
        h0, c0 = _E2_LSTM.init_hidden(feats)
        h, c = h0[0], c0[0]
        cur = torch.tensor([2], dtype=torch.long, device=DEVICE)
        w_ih = _E2_LSTM.lstm.weight_ih_l0
        w_hh = _E2_LSTM.lstm.weight_hh_l0
        b_ih = _E2_LSTM.lstm.bias_ih_l0
        b_hh = _E2_LSTM.lstm.bias_hh_l0
        H = h.shape[-1]
        for t in range(max_len):
            emb = _E2_LSTM.embed(cur)
            h_prev, c_prev = h.clone(), c.clone()
            gates = emb @ w_ih.t() + b_ih + h_prev @ w_hh.t() + b_hh
            i_g = torch.sigmoid(gates[:, 0:H])
            f_g = torch.sigmoid(gates[:, H:2 * H])
            g_g = torch.tanh(gates[:, 2 * H:3 * H])
            o_g = torch.sigmoid(gates[:, 3 * H:4 * H])
            c = f_g * c_prev + i_g * g_g
            h = o_g * torch.tanh(c)

            logits = _E2_LSTM.fc_out(h)[0]
            probs = torch.softmax(logits.float(), dim=0)
            nid = int(probs.argmax().item())
            steps.append({
                "t": t,
                "input_id": int(cur.item()),
                "input_tok": _E2_ITOS[int(cur.item())],
                "pred_id": nid,
                "pred_tok": _E2_ITOS[nid],
                "h_prev": h_prev[0].cpu().numpy(),
                "c_prev": c_prev[0].cpu().numpy(),
                "f_gate": f_g[0].cpu().numpy(),
                "i_gate": i_g[0].cpu().numpy(),
                "g_cand": g_g[0].cpu().numpy(),
                "o_gate": o_g[0].cpu().numpy(),
                "c_curr": c[0].cpu().numpy(),
                "h_curr": h[0].cpu().numpy(),
                "logits": logits.cpu().numpy(),
                "probs": probs.cpu().numpy(),
            })
            if nid == 3:
                break
            cur = torch.tensor([nid], dtype=torch.long, device=DEVICE)
    return steps


@app.get("/api/exp2/meta")
def exp2_meta():
    _load_e2()
    return {
        "device": str(DEVICE),
        "vocab_size": len(_E2_ITOS),
        "encoder_layers": E2_ENC_SPECS,
        "samples": [
            {"file_name": s["file_name"], "split": s["split"], "category": s["category"], "difficulty": s["difficulty"], "reference_1": s["reference_1"]}
            for s in _E2_OWN_META
        ],
        "evaluation": {
            "rnn": _E2_EVAL["rnn"],
            "lstm": _E2_EVAL["lstm"],
            "uncomputed_metrics": ["METEOR", "CIDEr", "SPICE"],
        },
    }


@app.post("/api/exp2/infer")
async def exp2_infer(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
):
    _load_e2()
    gt_refs = []
    if file is not None:
        raw = await file.read()
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    elif sample_name:
        p = E2_OWN / sample_name
        if not p.is_file():
            raise HTTPException(404, "Sample image not found")
        pil_img = Image.open(p).convert("RGB")
        meta = next((s for s in _E2_OWN_META if s["file_name"] == sample_name), None)
        if meta:
            gt_refs = meta["all_references"]
    else:
        raise HTTPException(400, "Provide file or sample_name")

    resized = pil_img.resize((224, 224))
    x = E2_TFM(pil_img).unsqueeze(0).to(DEVICE)

    enc_maps: Dict[str, torch.Tensor] = {}
    handles = [
        _E2_ENC.conv1.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("conv1_raw", o.detach().cpu())),
        _E2_ENC.relu.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("conv1", o.detach().cpu())),
        _E2_ENC.maxpool.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("maxpool", o.detach().cpu())),
        _E2_ENC.layer1.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("layer1", o.detach().cpu())),
        _E2_ENC.layer2.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("layer2", o.detach().cpu())),
        _E2_ENC.layer3.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("layer3", o.detach().cpu())),
        _E2_ENC.layer4.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("layer4", o.detach().cpu())),
    ]
    t0 = time.perf_counter()
    with torch.inference_mode():
        feats = _E2_ENC(x)  # [1, 2048]
    for h in handles:
        h.remove()
    enc_ms = (time.perf_counter() - t0) * 1000.0

    rnn_steps = _decode_rnn_full(feats)
    lstm_steps = _decode_lstm_full(feats)
    fv = feats[0].cpu().numpy()

    sid = uuid.uuid4().hex[:12]
    _put_cache(_E2_CACHE, sid, {
        "enc_maps": enc_maps,
        "feature_vector": fv,
        "rnn_steps": rnn_steps,
        "lstm_steps": lstm_steps,
        "gt_refs": gt_refs,
    })

    rnn_caption = " ".join(s["pred_tok"] for s in rnn_steps if s["pred_tok"] != "<END>")
    lstm_caption = " ".join(s["pred_tok"] for s in lstm_steps if s["pred_tok"] != "<END>")

    return {
        "session_id": sid,
        "enc_ms": round(enc_ms, 2),
        "preprocessing": {
            "orig_size": f"{pil_img.width}×{pil_img.height}",
            "resized_size": "224×224",
            "channels": 3,
            "tensor_shape": [1, 3, 224, 224],
            "orig_img": _pil_to_b64(pil_img.resize((224, int(224 * pil_img.height / max(1, pil_img.width))))),
            "resized_img": _pil_to_b64(resized),
        },
        "feature_stats": _tensor_stats(feats),
        "rnn_caption": rnn_caption,
        "lstm_caption": lstm_caption,
        "rnn_tokens": [{"t": s["t"], "in": s["input_tok"], "out": s["pred_tok"]} for s in rnn_steps],
        "lstm_tokens": [{"t": s["t"], "in": s["input_tok"], "out": s["pred_tok"]} for s in lstm_steps],
        "gt_refs": gt_refs,
    }


@app.get("/api/exp2/encoder_layer")
def exp2_encoder_layer(
    sid: str = Query(...),
    layer: str = Query("conv1"),
    mode: str = Query("activated"),
    ch: int = Query(0),
    top_k: int = Query(16),
):
    entry = _E2_CACHE.get(sid)
    if not entry:
        raise HTTPException(404, "Session expired")
    key = "conv1_raw" if (layer == "conv1" and mode == "raw" and "conv1_raw" in entry["enc_maps"]) else layer
    t = entry["enc_maps"].get(key)
    if t is None:
        raise HTTPException(404, f"Layer {layer} not found")
    arr = t[0].numpy()
    c_count, h, w = arr.shape
    ch = max(0, min(c_count - 1, ch))
    mean_abs = np.mean(np.abs(arr), axis=(1, 2))
    top_idxs = np.argsort(-mean_abs)[: min(top_k, c_count)].tolist()
    thumbs = [
        {"ch": int(i), "score": round(float(mean_abs[i]), 3), "img": _array_to_png_b64(arr[i], "heat", size=56)}
        for i in top_idxs
    ]
    spec = next((sp for sp in E2_ENC_SPECS if sp["id"] == layer), {})
    return {
        "layer": layer,
        "mode_used": "raw" if key.endswith("_raw") else "activated",
        "has_raw": (layer == "conv1"),
        "shape": [1, int(c_count), int(h), int(w)],
        "stats": _tensor_stats(t),
        "selected_ch": ch,
        "selected_img": _array_to_png_b64(arr[ch], "heat", size=224),
        "thumbs": thumbs,
        "spec": spec,
    }


@app.get("/api/exp2/feature_vector")
def exp2_feature_vector(sid: str = Query(...), offset: int = Query(0), limit: int = Query(128)):
    entry = _E2_CACHE.get(sid)
    if not entry:
        raise HTTPException(404, "Session expired")
    fv = entry["feature_vector"]
    offset = max(0, min(len(fv) - 1, offset))
    limit = max(16, min(256, limit))
    sl = fv[offset: offset + limit]
    return {
        "total_dims": int(len(fv)),
        "offset": offset,
        "limit": limit,
        "stats": _tensor_stats(torch.from_numpy(fv)),
        "values": [round(float(v), 5) for v in sl],
        "overview_strip": _vector_to_strip_b64(fv[:512], height=28, sigmoid=False),
    }


@app.get("/api/exp2/decoder_step")
def exp2_decoder_step(
    sid: str = Query(...),
    model: str = Query("lstm"),
    t: int = Query(0),
    topk: int = Query(5),
):
    entry = _E2_CACHE.get(sid)
    if not entry:
        raise HTTPException(404, "Session expired")
    steps = entry["lstm_steps"] if model == "lstm" else entry["rnn_steps"]
    t = max(0, min(len(steps) - 1, t))
    s = steps[t]

    probs = s["probs"]
    logits = s["logits"]
    order = np.argsort(-probs)[: min(topk, 50)]
    candidates = [
        {"rank": r + 1, "id": int(i), "word": _E2_ITOS[int(i)], "prob": round(float(probs[i]), 5), "logit": round(float(logits[i]), 3)}
        for r, i in enumerate(order)
    ]

    resp = {
        "model": model,
        "t": s["t"],
        "total_steps": len(steps),
        "input_tok": s["input_tok"],
        "pred_tok": s["pred_tok"],
        "h_prev_strip": _vector_to_strip_b64(s["h_prev"][:128], height=22),
        "h_curr_strip": _vector_to_strip_b64(s["h_curr"][:128], height=22),
        "h_curr_stats": _tensor_stats(torch.from_numpy(s["h_curr"])),
        "candidates": candidates,
    }
    if model == "lstm":
        resp["gates"] = {
            "f": {"strip": _vector_to_strip_b64(s["f_gate"][:128], height=26, sigmoid=True), "stats": _tensor_stats(torch.from_numpy(s["f_gate"]))},
            "i": {"strip": _vector_to_strip_b64(s["i_gate"][:128], height=26, sigmoid=True), "stats": _tensor_stats(torch.from_numpy(s["i_gate"]))},
            "g": {"strip": _vector_to_strip_b64(s["g_cand"][:128], height=26, sigmoid=False), "stats": _tensor_stats(torch.from_numpy(s["g_cand"]))},
            "o": {"strip": _vector_to_strip_b64(s["o_gate"][:128], height=26, sigmoid=True), "stats": _tensor_stats(torch.from_numpy(s["o_gate"]))},
            "c_prev": {"strip": _vector_to_strip_b64(s["c_prev"][:128], height=22, sigmoid=False), "stats": _tensor_stats(torch.from_numpy(s["c_prev"]))},
            "c_curr": {"strip": _vector_to_strip_b64(s["c_curr"][:128], height=22, sigmoid=False), "stats": _tensor_stats(torch.from_numpy(s["c_curr"]))},
        }
    return resp


# Serve static frontend
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/{page_name}")
def serve_page(page_name: str):
    p = STATIC_DIR / page_name
    if p.is_file() and p.suffix in (".html", ".css", ".js", ".png", ".svg"):
        return FileResponse(str(p))
    raise HTTPException(404, "Page not found")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
