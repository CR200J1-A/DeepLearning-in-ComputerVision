"""Export pure-browser static assets for GitHub Pages (docs/lab/).

1. Exp 1: Multi-output ONNX models (basic_viz.onnx, resnet_viz.onnx, dscnn_viz.onnx)
   that expose REAL intermediate tensors (Conv/ReLU/Pool, ResNet Main/Shortcut/Sum/Out,
   DS-CNN DW/PW/Out) with zero extra weight parameters, plus exp1_meta.json and sample PNGs.
2. Exp 2: Compact real PyTorch Forward-Hook JSON snapshots for all 31 self-captured photos
   (ResNet50 conv1..layer4 first 8 channels quantized to uint8, full 2048-d vector,
   real Vanilla RNN h_t, real manual LSTM f/i/g/o/c/h gates, Top-10 probs & logits),
   plus exp2_meta.json with real BLEU-1~4 evaluation metrics.

Run with:
    C:\\Users\\Jyi-Lenovo\\miniconda3\\envs\\pytorch_learning\\python.exe interactive_lab/export_static.py
"""
from __future__ import annotations

import base64
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "interactive_lab"))
import app as lab_app  # noqa: E402

DOCS_MODELS = ROOT / "docs" / "models" / "lab"
DOCS_SNAPS = DOCS_MODELS / "exp2_snapshots"
DOCS_E1_SAMPLES = ROOT / "docs" / "assets" / "lab" / "e1_samples"


class BasicVizWrapper(nn.Module):
    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x):
        b1, b2, b3 = self.m.features[0], self.m.features[1], self.m.features[2]
        # Block 1
        x = b1[0](x)
        b1_c1_raw = b1[1](x)
        b1_c1_act = b1[2](b1_c1_raw)
        x = b1[3](b1_c1_act)
        b1_p_raw = b1[4](x)
        x = b1[5](b1_p_raw)
        b1_p_act = b1[6](x)
        # Block 2
        x = b2[0](b1_p_act)
        b2_c1_raw = b2[1](x)
        b2_c1_act = b2[2](b2_c1_raw)
        x = b2[3](b2_c1_act)
        b2_p_raw = b2[4](x)
        x = b2[5](b2_p_raw)
        b2_p_act = b2[6](x)
        # Block 3
        x = b3[0](b2_p_act)
        b3_c1_raw = b3[1](x)
        b3_c1_act = b3[2](b3_c1_raw)
        x = b3[3](b3_c1_act)
        b3_p_raw = b3[4](x)
        x = b3[5](b3_p_raw)
        b3_p_act = b3[6](x)

        logits = self.m.classifier(b3_p_act)
        return (
            logits,
            b1_c1_raw, b1_c1_act, b1_p_raw, b1_p_act,
            b2_c1_raw, b2_c1_act, b2_p_raw, b2_p_act,
            b3_c1_raw, b3_c1_act, b3_p_raw, b3_p_act,
        )


class ResNetVizWrapper(nn.Module):
    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x):
        stem_raw = self.m.stem[1](self.m.stem[0](x))
        stem_act = self.m.stem[2](stem_raw)

        # Block 0 (downsample) + Block 1
        b0 = self.m.features[0]
        b0_main = b0.body(stem_act)
        b0_sc = b0.shortcut(stem_act)
        b0_sum = b0_main + b0_sc
        b0_out = b0.relu(b0_sum)
        res1_act = self.m.features[1](b0_out)

        # Block 2 (downsample) + Block 3
        b2 = self.m.features[2]
        b2_main = b2.body(res1_act)
        b2_sc = b2.shortcut(res1_act)
        b2_sum = b2_main + b2_sc
        b2_out = b2.relu(b2_sum)
        res2_act = self.m.features[3](b2_out)

        # Block 4 (downsample) + Block 5
        b4 = self.m.features[4]
        b4_main = b4.body(res2_act)
        b4_sc = b4.shortcut(res2_act)
        b4_sum = b4_main + b4_sc
        b4_out = b4.relu(b4_sum)
        res3_act = self.m.features[5](b4_out)

        logits = self.m.classifier(res3_act)
        return (
            logits,
            stem_raw, stem_act,
            b0_main, b0_sc, b0_sum, b0_out, res1_act,
            b2_main, b2_sc, b2_sum, b2_out, res2_act,
            b4_main, b4_sc, b4_sum, b4_out, res3_act,
        )


class DSCNNVizWrapper(nn.Module):
    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x):
        b1, b2, b3 = self.m.features[0], self.m.features[1], self.m.features[2]

        def run_blk(blk, inp):
            std = blk[2](blk[1](blk[0](inp)))
            dw_raw = blk[4](blk[3](std))
            dw_act = blk[5](dw_raw)
            pw_raw = blk[7](blk[6](dw_act))
            pw_act = blk[8](pw_raw)
            out = blk[9](pw_act)
            return std, dw_raw, dw_act, pw_raw, pw_act, out

        b1_std, b1_dw_raw, b1_dw_act, b1_pw_raw, b1_pw_act, b1_out = run_blk(b1, x)
        b2_std, b2_dw_raw, b2_dw_act, b2_pw_raw, b2_pw_act, b2_out = run_blk(b2, b1_out)
        b3_std, b3_dw_raw, b3_dw_act, b3_pw_raw, b3_pw_act, b3_out = run_blk(b3, b2_out)
        logits = self.m.classifier(b3_out)
        return (
            logits,
            b1_std, b1_dw_raw, b1_dw_act, b1_pw_raw, b1_pw_act, b1_out,
            b2_std, b2_dw_raw, b2_dw_act, b2_pw_raw, b2_pw_act, b2_out,
            b3_std, b3_dw_raw, b3_dw_act, b3_pw_raw, b3_pw_act, b3_out,
        )


def export_exp1():
    print("=== Exporting Exp 1 multi-output ONNX models ===")
    DOCS_MODELS.mkdir(parents=True, exist_ok=True)
    DOCS_E1_SAMPLES.mkdir(parents=True, exist_ok=True)
    lab_app._load_e1()
    dummy = torch.randn(1, 1, 64, 64)

    specs = [
        (
            "basic",
            BasicVizWrapper(lab_app._E1_MODELS["basic"].cpu().eval()),
            [
                "logits",
                "b1_c1_raw", "b1_c1_act", "b1_p_raw", "b1_p_act",
                "b2_c1_raw", "b2_c1_act", "b2_p_raw", "b2_p_act",
                "b3_c1_raw", "b3_c1_act", "b3_p_raw", "b3_p_act",
            ],
        ),
        (
            "resnet",
            ResNetVizWrapper(lab_app._E1_MODELS["resnet"].cpu().eval()),
            [
                "logits",
                "stem_raw", "stem_act",
                "b0_main", "b0_sc", "b0_sum", "b0_out", "res1_act",
                "b2_main", "b2_sc", "b2_sum", "b2_out", "res2_act",
                "b4_main", "b4_sc", "b4_sum", "b4_out", "res3_act",
            ],
        ),
        (
            "dscnn",
            DSCNNVizWrapper(lab_app._E1_MODELS["dscnn"].cpu().eval()),
            [
                "logits",
                "b1_std", "b1_dw_raw", "b1_dw_act", "b1_pw_raw", "b1_pw_act", "b1_out",
                "b2_std", "b2_dw_raw", "b2_dw_act", "b2_pw_raw", "b2_pw_act", "b2_out",
                "b3_std", "b3_dw_raw", "b3_dw_act", "b3_pw_raw", "b3_pw_act", "b3_out",
            ],
        ),
    ]

    for name, wrapper, out_names in specs:
        out_path = DOCS_MODELS / f"{name}_viz.onnx"
        torch.onnx.export(
            wrapper,
            dummy,
            str(out_path),
            input_names=["input"],
            output_names=out_names,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  Exported {out_path.name}: {mb:.2f} MB ({len(out_names)} outputs)")

    # Copy 16 handwritten samples
    samples_meta = []
    for s in lab_app._E1_SAMPLES:
        dst_name = f"{s['id']}.png"
        with Image.open(s["path"]) as im:
            im.convert("L").save(DOCS_E1_SAMPLES / dst_name, format="PNG")
        samples_meta.append({
            "id": s["id"],
            "label": s["label"],
            "split": s["split"],
            "src": f"../assets/lab/e1_samples/{dst_name}",
        })

    grad_data = {}
    if lab_app.E1_GRAD.is_file():
        grad_data = json.loads(lab_app.E1_GRAD.read_text(encoding="utf-8"))

    meta = {
        "num_classes": len(lab_app._E1_CLASSES),
        "input_shape": [1, 1, 64, 64],
        "classes": lab_app._E1_CLASSES,
        "layers": lab_app.E1_LAYER_SPECS,
        "params": {k: int(sum(p.numel() for p in m.parameters())) for k, m in lab_app._E1_MODELS.items()},
        "official_metrics": {
            "basic": {"pub_val": 95.20, "official_test": 93.49, "hw_val": 78.01, "hw_test": 86.09},
            "resnet": {"pub_val": 96.62, "official_test": 95.38, "hw_val": 50.38, "hw_test": 58.61},
            "dscnn": {"pub_val": 94.31, "official_test": 92.67, "hw_val": 68.03, "hw_test": 80.79},
        },
        "samples": samples_meta,
        "grad_verify": grad_data,
    }
    meta_path = DOCS_MODELS / "exp1_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  Wrote {meta_path.name}: {meta_path.stat().st_size / 1024:.1f} KB")


def _quantize_ch(arr2d: np.ndarray, max_size: int = 28) -> dict:
    t = torch.from_numpy(arr2d.astype(np.float32))[None, None]
    h, w = arr2d.shape
    if max(h, w) > max_size:
        t = F.interpolate(t, size=(max_size, max_size), mode="bilinear", align_corners=False)
    a = t[0, 0].numpy()
    mn, mx = float(a.min()), float(a.max())
    if mx - mn < 1e-8:
        q = np.zeros_like(a, dtype=np.uint8)
    else:
        q = np.clip(np.round((a - mn) / (mx - mn) * 255.0), 0, 255).astype(np.uint8)
    return {
        "h": int(a.shape[0]),
        "w": int(a.shape[1]),
        "min": round(mn, 4),
        "max": round(mx, 4),
        "u8": base64.b64encode(q.tobytes()).decode("ascii"),
    }


def _pack_layer(tensor: torch.Tensor, max_ch: int = 8, max_size: int = 28) -> dict:
    arr = tensor[0].float().cpu().numpy()  # (C, H, W)
    c, h, w = arr.shape
    ch_stats = []
    channels = []
    for i in range(min(c, max_ch)):
        a = arr[i]
        ch_stats.append({
            "min": round(float(a.min()), 4),
            "max": round(float(a.max()), 4),
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
        })
        channels.append(_quantize_ch(a, max_size=max_size))
    return {
        "shape": [int(c), int(h), int(w)],
        "stats": {
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
        },
        "num_stored": len(channels),
        "ch_stats": ch_stats,
        "channels": channels,
    }


def _vec_stats(v: np.ndarray) -> dict:
    return {
        "min": round(float(v.min()), 4),
        "max": round(float(v.max()), 4),
        "mean": round(float(v.mean()), 4),
        "std": round(float(v.std()), 4),
    }


def _pack_top10(probs: np.ndarray, logits: np.ndarray, itos: list[str]) -> list[dict]:
    idxs = np.argsort(probs)[::-1][:10]
    return [
        {
            "rank": r + 1,
            "id": int(i),
            "word": itos[int(i)],
            "prob": round(float(probs[i]), 5),
            "logit": round(float(logits[i]), 3),
        }
        for r, i in enumerate(idxs)
    ]


def export_exp2():
    print("=== Exporting Exp 2 real PyTorch hook snapshots ===")
    DOCS_SNAPS.mkdir(parents=True, exist_ok=True)
    lab_app._load_e2()

    total_kb = 0.0
    for s in lab_app._E2_OWN_META:
        fname = s["file_name"]
        stem = Path(fname).stem
        pil_img = Image.open(lab_app.E2_OWN / fname).convert("RGB")
        x = lab_app.E2_TFM(pil_img).unsqueeze(0).to(lab_app.DEVICE)

        enc_maps = {}
        handles = [
            lab_app._E2_ENC.conv1.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("conv1_raw", o.detach().cpu())),
            lab_app._E2_ENC.relu.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("conv1", o.detach().cpu())),
            lab_app._E2_ENC.maxpool.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("maxpool", o.detach().cpu())),
            lab_app._E2_ENC.layer1.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("layer1", o.detach().cpu())),
            lab_app._E2_ENC.layer2.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("layer2", o.detach().cpu())),
            lab_app._E2_ENC.layer3.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("layer3", o.detach().cpu())),
            lab_app._E2_ENC.layer4.register_forward_hook(lambda _, __, o: enc_maps.__setitem__("layer4", o.detach().cpu())),
        ]
        with torch.inference_mode():
            feats = lab_app._E2_ENC(x).flatten(1)
        for h in handles:
            h.remove()

        rnn_steps_raw = lab_app._decode_rnn_full(feats)
        lstm_steps_raw = lab_app._decode_lstm_full(feats)

        fvec = feats[0].float().cpu().numpy()
        rnn_steps = [
            {
                "t": st["t"],
                "input_tok": st["input_tok"],
                "pred_tok": st["pred_tok"],
                "h_prev_64": [round(float(v), 4) for v in st["h_prev"][:64]],
                "h_curr_64": [round(float(v), 4) for v in st["h_curr"][:64]],
                "h_stats": _vec_stats(st["h_curr"]),
                "top10": _pack_top10(st["probs"], st["logits"], lab_app._E2_ITOS),
            }
            for st in rnn_steps_raw
        ]
        lstm_steps = [
            {
                "t": st["t"],
                "input_tok": st["input_tok"],
                "pred_tok": st["pred_tok"],
                "f_64": [round(float(v), 4) for v in st["f_gate"][:64]],
                "i_64": [round(float(v), 4) for v in st["i_gate"][:64]],
                "g_64": [round(float(v), 4) for v in st["g_cand"][:64]],
                "o_64": [round(float(v), 4) for v in st["o_gate"][:64]],
                "c_64": [round(float(v), 4) for v in st["c_curr"][:64]],
                "h_64": [round(float(v), 4) for v in st["h_curr"][:64]],
                "f_stats": _vec_stats(st["f_gate"]),
                "i_stats": _vec_stats(st["i_gate"]),
                "g_stats": _vec_stats(st["g_cand"]),
                "o_stats": _vec_stats(st["o_gate"]),
                "c_stats": _vec_stats(st["c_curr"]),
                "h_stats": _vec_stats(st["h_curr"]),
                "top10": _pack_top10(st["probs"], st["logits"], lab_app._E2_ITOS),
            }
            for st in lstm_steps_raw
        ]

        enc_packed = {}
        for k in ("conv1_raw", "conv1", "maxpool", "layer1", "layer2", "layer3", "layer4"):
            enc_packed[k] = _pack_layer(enc_maps[k], max_ch=8, max_size=28)

        snap = {
            "file_name": fname,
            "img_src": f"../assets/exp2/own_thumbs/{fname}",
            "orig_size": list(pil_img.size),
            "split": s["split"],
            "category": s["category"],
            "difficulty": s["difficulty"],
            "ground_truth": s["all_references"],
            "enc_layers": enc_packed,
            "feature_vector": {
                "dim": int(len(fvec)),
                "stats": _vec_stats(fvec),
                "values": [round(float(v), 3) for v in fvec],
            },
            "rnn": {
                "caption": " ".join(st["pred_tok"] for st in rnn_steps_raw if st["pred_tok"] != "<end>"),
                "steps": rnn_steps,
            },
            "lstm": {
                "caption": " ".join(st["pred_tok"] for st in lstm_steps_raw if st["pred_tok"] != "<end>"),
                "steps": lstm_steps,
            },
        }
        out_p = DOCS_SNAPS / f"{stem}.json"
        out_p.write_text(json.dumps(snap, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        total_kb += out_p.stat().st_size / 1024

    meta = {
        "vocab_size": len(lab_app._E2_ITOS),
        "encoder_layers": lab_app.E2_ENC_SPECS,
        "samples": [
            {
                "file_name": s["file_name"],
                "stem": Path(s["file_name"]).stem,
                "split": s["split"],
                "category": s["category"],
                "difficulty": s["difficulty"],
                "reference_1": s["reference_1"],
                "thumb": f"../assets/exp2/own_thumbs/{s['file_name']}",
            }
            for s in lab_app._E2_OWN_META
        ],
        "evaluation": {
            "rnn": lab_app._E2_EVAL["rnn"],
            "lstm": lab_app._E2_EVAL["lstm"],
            "uncomputed_metrics": ["METEOR", "CIDEr", "SPICE"],
        },
    }
    meta_path = DOCS_MODELS / "exp2_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  Exported {len(lab_app._E2_OWN_META)} snapshots: {total_kb:.1f} KB total (avg {total_kb / len(lab_app._E2_OWN_META):.1f} KB/photo)")
    print(f"  Wrote {meta_path.name}: {meta_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    export_exp1()
    export_exp2()
    print("=== ALL STATIC EXPORTS COMPLETE ===")
