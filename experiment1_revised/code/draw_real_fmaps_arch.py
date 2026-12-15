"""Render real forward-hook intermediate feature maps inside ResNet.svg and DS_CNN.svg.
Maintains the exact 1600 x 860 canvas, >= 24 px typography, and unified palette of HOG_MLP.svg.
"""
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle, FancyArrowPatch
from matplotlib.transforms import Affine2D
from PIL import Image, ImageOps

from train_full import ROOT, SmallResNet, DSCNN, make_transform

OUT_DIR = ROOT / "report" / "figures" / "network_architectures"
TIE_PATH = ROOT / "dataset" / "handwritten" / "test" / "characters" / "铁" / "铁_001_r01_c02.png"
RESNET_CKPT = ROOT / "result/remote_20261212_2255/resnet/result/resnet/20261212_230023/resnet/best.pt"
DSCNN_CKPT = ROOT / "result/remote_20261212_2255/dscnn/result/dscnn/20261212_230023/dscnn/best.pt"

BG_PANEL = "#f2f3f4"
INK = "#19252d"
MUTED = "#3d4c54"
GREEN_LIGHT = "#addbc9"
GREEN = "#8fcfb6"
BLUE_LIGHT = "#b8d9eb"
BLUE = "#6bb2e2"
ORANGE_LIGHT = "#f7c4a5"
ORANGE = "#ee7d63"
SLATE = "#7e8f97"
SLATE_LIGHT = "#b5c1c6"
GRAY_BOX = "#d8dfe3"

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["svg.fonttype"] = "none"

CW, CH = 1600.0, 910.0


def new_canvas():
    fig = plt.figure(figsize=(CW / 72.0, CH / 72.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, CW)
    ax.set_ylim(0, CH)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def draw_arrow(ax, x1, y1, x2, y2, lw=2.8, color=INK):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=12,head_width=6.8",
            color=color, linewidth=lw, mutation_scale=1.0, zorder=3,
        )
    )


def draw_rbox(ax, x, y, w, h, label, facecolor, fontsize=24, edgecolor="none", lw=1.8):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.5,rounding_size=8",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fontsize, color=INK, linespacing=1.16, zorder=4)


def norm_top_channel(tensor_chw: np.ndarray) -> np.ndarray:
    """Pick channel with highest mean absolute activation and normalize to [0, 1]."""
    idx = int(np.abs(tensor_chw).mean(axis=(1, 2)).argmax())
    fm = tensor_chw[idx]
    lo, hi = float(fm.min()), float(fm.max())
    if hi - lo < 1e-8:
        return np.zeros_like(fm, dtype=np.float32)
    return ((fm - lo) / (hi - lo)).astype(np.float32)


def tint_map(fmap_01: np.ndarray, bg_hex: str, ink_hex: str, invert: bool = False) -> np.ndarray:
    g = (1.0 - fmap_01) if invert else fmap_01
    bg = np.array([int(bg_hex[i:i+2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255.0
    ink = np.array([int(ink_hex[i:i+2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255.0
    return g[..., None] * bg + (1.0 - g[..., None]) * ink


def draw_fmap_stack(ax, fmap_01, x, y, w, h, skew, bg_hex, ink_hex, layers=4, dx=6.5, invert=False, interp="nearest"):
    # Back layers
    for i in range(layers - 1, 0, -1):
        ox = x + i * dx
        pts = [(ox, y), (ox + w, y + skew), (ox + w, y + h + skew), (ox, y + h)]
        ax.add_patch(Polygon(pts, closed=True, facecolor=bg_hex, edgecolor="white", linewidth=2.0, zorder=2))
    # Front layer with real activation map
    pts = [(x, y), (x + w, y + skew), (x + w, y + h + skew), (x, y + h)]
    clip_poly = Polygon(pts, closed=True, facecolor=bg_hex, edgecolor="white", linewidth=2.0, zorder=3)
    ax.add_patch(clip_poly)
    rgb = tint_map(fmap_01, bg_hex, ink_hex, invert=invert)
    art = ax.imshow(rgb, extent=(0, w, 0, h), origin="upper", interpolation=interp, zorder=4)
    mat = np.array([[1.0, 0.0, x], [skew / w, 1.0, y], [0.0, 0.0, 1.0]])
    art.set_transform(Affine2D(mat) + ax.transData)
    art.set_clip_path(clip_poly)


def draw_flat_thumb(ax, fmap_01, x, y, size, bg_hex, ink_hex, border_hex="#8ea0aa", invert=False):
    rgb = tint_map(fmap_01, bg_hex, ink_hex, invert=invert)
    ax.imshow(rgb, extent=(x, x + size, y, y + size), origin="upper", interpolation="nearest", zorder=3)
    ax.add_patch(Rectangle((x, y), size, size, facecolor="none", edgecolor=border_hex, linewidth=2.0, zorder=4))


def draw_vector_bar(ax, x, y, w, h, n_seg=10, color_a=SLATE, color_b=SLATE_LIGHT):
    sh = h / n_seg
    for i in range(n_seg):
        c = color_a if i % 2 == 0 else color_b
        ax.add_patch(Rectangle((x, y + i * sh), w, sh, facecolor=c, edgecolor="white", linewidth=1.6, zorder=2))


def draw_fc_bipartite(ax, x1, x2, y_bot, y_top, n1, n2, r=9.2):
    ys1 = np.linspace(y_bot, y_top, n1)
    pad = (y_top - y_bot) * 0.08 if n2 < n1 else 0
    ys2 = np.linspace(y_bot + pad, y_top - pad, n2)
    for a in ys1:
        for b in ys2:
            ax.plot([x1, x2], [a, b], color="#5a6972", linewidth=1.15, alpha=0.78, zorder=1)
    for y in ys1:
        ax.add_patch(Circle((x1, y), r, facecolor="white", edgecolor=INK, linewidth=2.2, zorder=3))
    for y in ys2:
        ax.add_patch(Circle((x2, y), r, facecolor="white", edgecolor=INK, linewidth=2.2, zorder=3))


def load_tie_gray_and_tensor():
    im_raw = Image.open(TIE_PATH).convert("L")
    im_pad = ImageOps.contain(im_raw, (56, 56))
    canvas = Image.new("L", (64, 64), 255)
    canvas.paste(im_pad, ((64 - im_pad.width) // 2, (64 - im_pad.height) // 2))
    gray = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = make_transform(64, False)(im_raw).unsqueeze(0)
    return gray, tensor


def extract_resnet_maps(x):
    ckpt = torch.load(RESNET_CKPT, map_location="cpu", weights_only=True)
    model = SmallResNet(len(ckpt["class_to_idx"])).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    acts = {}
    hooks = [
        model.stem.register_forward_hook(lambda m, inp, out: acts.__setitem__("stem", out[0].detach().numpy())),
        model.features[0].register_forward_hook(lambda m, inp, out: acts.__setitem__("s1_in", inp[0][0].detach().numpy())),
        model.features[1].register_forward_hook(lambda m, inp, out: acts.__setitem__("s1", out[0].detach().numpy())),
        model.features[1].body.register_forward_hook(lambda m, inp, out: acts.__setitem__("rb_fx", out[0].detach().numpy())),
        model.features[3].register_forward_hook(lambda m, inp, out: acts.__setitem__("s2", out[0].detach().numpy())),
        model.features[5].register_forward_hook(lambda m, inp, out: acts.__setitem__("s3", out[0].detach().numpy())),
    ]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return {k: norm_top_channel(v) for k, v in acts.items()}


def extract_dscnn_maps(x):
    ckpt = torch.load(DSCNN_CKPT, map_location="cpu", weights_only=True)
    model = DSCNN(len(ckpt["class_to_idx"])).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    acts = {}
    hooks = [
        model.features[0].register_forward_hook(lambda m, inp, out: acts.__setitem__("b1", out[0].detach().numpy())),
        model.features[0][2].register_forward_hook(lambda m, inp, out: acts.__setitem__("dw_in", out[0].detach().numpy())),
        model.features[0][5].register_forward_hook(lambda m, inp, out: acts.__setitem__("dw_out", out[0].detach().numpy())),
        model.features[0][8].register_forward_hook(lambda m, inp, out: acts.__setitem__("pw_out", out[0].detach().numpy())),
        model.features[1].register_forward_hook(lambda m, inp, out: acts.__setitem__("b2", out[0].detach().numpy())),
        model.features[2].register_forward_hook(lambda m, inp, out: acts.__setitem__("b3", out[0].detach().numpy())),
    ]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return {k: norm_top_channel(v) for k, v in acts.items()}


def build_resnet(tie_gray, maps):
    fig, ax = new_canvas()
    ax.text(22, 846, "Hierarchical Residual Feature Extraction", fontsize=42, fontweight="bold", fontstyle="italic", color=INK)
    ax.text(1042, 846, "Classification", fontsize=43, fontweight="bold", fontstyle="italic", color=INK)
    ax.add_patch(Rectangle((16, 318), 998, 496, facecolor=BG_PANEL, edgecolor="none", zorder=0))

    # Input (1x64x64)
    draw_fmap_stack(ax, tie_gray, 38, 484, 102, 182, 34, GREEN_LIGHT, "#244c3f", layers=1, invert=False, interp="bilinear")
    ax.text(89, 756, r"$1 \times 64 \times 64$", fontsize=26, color=INK, ha="center", va="center", rotation=17)
    ax.text(89, 386, "Input", fontsize=28, color=INK, ha="center")

    draw_arrow(ax, 152, 580, 190, 580)

    # Stem (32x64x64)
    draw_fmap_stack(ax, maps["stem"], 202, 484, 86, 182, 34, GREEN_LIGHT, "#244c3f", layers=3, dx=6.5, invert=True)
    ax.text(250, 756, r"$32 \times 64 \times 64$", fontsize=25, color=INK, ha="center", va="center", rotation=17)
    ax.text(250, 386, "Stem", fontsize=28, color=INK, ha="center")
    ax.text(250, 344, "3×3 Conv", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 316, 580, 354, 580)

    # Stage 1 (32x32x32)
    draw_fmap_stack(ax, maps["s1"], 366, 490, 84, 172, 32, GREEN, "#1c4d3c", layers=4, dx=6.5, invert=True)
    ax.text(416, 756, r"$32 \times 32 \times 32$", fontsize=25, color=INK, ha="center", va="center", rotation=17)
    ax.text(416, 386, "Stage 1", fontsize=28, color=INK, ha="center")
    ax.text(416, 344, "2× ResBlk", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 488, 580, 526, 580)

    # Stage 2 (64x16x16)
    draw_fmap_stack(ax, maps["s2"], 538, 498, 80, 158, 29, BLUE, "#164463", layers=4, dx=6.5, invert=True)
    ax.text(586, 756, r"$64 \times 16 \times 16$", fontsize=25, color=INK, ha="center", va="center", rotation=17)
    ax.text(586, 386, "Stage 2", fontsize=28, color=INK, ha="center")
    ax.text(586, 344, "2× ResBlk", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 656, 580, 694, 580)

    # Stage 3 (128x8x8)
    draw_fmap_stack(ax, maps["s3"], 706, 506, 76, 144, 27, ORANGE, "#6e2918", layers=4, dx=6.5, invert=True)
    ax.text(752, 756, r"$128 \times 8 \times 8$", fontsize=25, color=INK, ha="center", va="center", rotation=17)
    ax.text(752, 386, "Stage 3", fontsize=28, color=INK, ha="center")
    ax.text(752, 344, "2× ResBlk", fontsize=24, color=MUTED, ha="center")

    # GAP -> Flatten
    draw_arrow(ax, 822, 580, 916, 580)
    ax.text(869, 604, "GAP", fontsize=26, color=INK, ha="center")
    draw_vector_bar(ax, 934, 472, 24, 224, n_seg=10)
    ax.text(944, 738, "128", fontsize=27, color=INK, ha="center")
    ax.text(944, 386, "Flatten", fontsize=26, color=INK, ha="center")

    # Classification
    draw_arrow(ax, 974, 580, 1084, 580)
    ax.text(1029, 604, "Drop", fontsize=25, color=INK, ha="center")
    ax.text(1029, 538, "0.2", fontsize=25, color=MUTED, ha="center")
    draw_fc_bipartite(ax, 1106, 1344, 468, 692, 7, 6, r=9.8)
    ax.text(1106, 738, "128", fontsize=28, color=INK, ha="center")
    ax.text(1344, 738, "3,926", fontsize=28, color=INK, ha="center")
    ax.text(1225, 386, "Linear", fontsize=29, color=INK, ha="center")
    draw_arrow(ax, 1368, 580, 1460, 580)
    ax.add_patch(Rectangle((1482, 468), 28, 224, facecolor=SLATE, edgecolor="none", zorder=2))
    ax.text(1496, 386, "Scores", fontsize=28, color=INK, ha="center")

    # Enlarged Residual Block zoom-out with larger real hook thumbnails
    ax.text(22, 260, "Residual Block  (Real Hook Activations on Stage 1, Block 2)",
            fontsize=35, fontweight="bold", fontstyle="italic", color=INK)
    yc, bh = 160, 84
    by = yc - bh / 2

    # Input thumbnail x
    draw_flat_thumb(ax, maps["s1_in"], 20, yc - 44, 88, GREEN_LIGHT, "#1c4d3c", invert=True)
    ax.text(64, yc - 76, r"Input $x$", fontsize=26, color=INK, ha="center")
    draw_arrow(ax, 114, yc, 184, yc, lw=3.0)

    # Shortcut branch
    ax.plot([148, 148], [yc, 38], color=INK, linewidth=3.0, zorder=2)
    ax.plot([148, 344], [38, 38], color=INK, linewidth=3.0, zorder=2)
    draw_rbox(ax, 348, 8, 608, 60, "Identity  |  AvgPool 2×2 → 1×1 Conv → BN", "#e8eef2",
              fontsize=26, edgecolor="#9fb3bf", lw=2.2)
    ax.plot([960, 1106], [38, 38], color=INK, linewidth=3.0, zorder=2)
    draw_arrow(ax, 1106, 38, 1106, yc - 35, lw=3.0)

    # Main branch
    draw_rbox(ax, 188, by, 194, bh, "Conv 3×3", GREEN, fontsize=28)
    draw_arrow(ax, 386, yc, 420, yc, lw=2.8)
    draw_rbox(ax, 424, by, 158, bh, "BN+ReLU", BLUE_LIGHT, fontsize=26)
    draw_arrow(ax, 586, yc, 620, yc, lw=2.8)
    draw_rbox(ax, 624, by, 210, bh, "Conv 3×3\n+ BN", GREEN, fontsize=26)
    draw_arrow(ax, 838, yc, 910, yc, lw=2.8)

    # F(x) thumbnail
    draw_flat_thumb(ax, maps["rb_fx"], 916, yc - 44, 88, ORANGE_LIGHT, "#6e2918", invert=True)
    ax.text(960, yc + 58, r"$F(x)$", fontsize=27, color=INK, ha="center")
    draw_arrow(ax, 1010, yc, 1070, yc, lw=2.8)

    # Sum node
    ax.add_patch(Circle((1106, yc), 31, facecolor="white", edgecolor=INK, linewidth=3.2, zorder=4))
    ax.text(1106, yc + 1, "+", fontsize=44, color=INK, ha="center", va="center", zorder=5)
    ax.text(1106, yc + 56, r"$F(x)+x$", fontsize=27, color=INK, ha="center")

    draw_arrow(ax, 1142, yc, 1208, yc, lw=3.0)
    draw_rbox(ax, 1212, by, 134, bh, "ReLU", ORANGE_LIGHT, fontsize=28)
    draw_arrow(ax, 1352, yc, 1420, yc, lw=3.0)

    # Output thumbnail
    draw_flat_thumb(ax, maps["s1"], 1428, yc - 44, 88, GREEN, "#1c4d3c", invert=True)
    ax.text(1472, yc - 76, "Output", fontsize=26, color=INK, ha="center")

    fig.savefig(OUT_DIR / "ResNet.svg", format="svg")
    fig.savefig(OUT_DIR / "ResNet.png", format="png", dpi=100)
    plt.close(fig)
    print("Saved ResNet.svg and .png with REAL hook feature maps")


def build_dscnn(tie_gray, maps):
    fig, ax = new_canvas()
    ax.text(22, 846, "Hierarchical Feature Extraction", fontsize=43, fontweight="bold", fontstyle="italic", color=INK)
    ax.text(1042, 846, "Classification", fontsize=43, fontweight="bold", fontstyle="italic", color=INK)
    ax.add_patch(Rectangle((16, 318), 998, 496, facecolor=BG_PANEL, edgecolor="none", zorder=0))

    # Input
    draw_fmap_stack(ax, tie_gray, 44, 482, 112, 196, 36, GREEN_LIGHT, "#244c3f", layers=1, invert=False, interp="bilinear")
    ax.text(100, 758, r"$1 \times 64 \times 64$", fontsize=27, color=INK, ha="center", va="center", rotation=17)
    ax.text(100, 386, "Input", fontsize=29, color=INK, ha="center")

    draw_arrow(ax, 172, 580, 224, 580)

    # DS-Block 1 (32x32x32)
    draw_fmap_stack(ax, maps["b1"], 238, 486, 98, 186, 34, GREEN, "#1c4d3c", layers=4, dx=7.5, invert=True)
    ax.text(298, 758, r"$32 \times 32 \times 32$", fontsize=27, color=INK, ha="center", va="center", rotation=17)
    ax.text(298, 386, "DS-Block 1", fontsize=28, color=INK, ha="center")
    ax.text(298, 344, "MaxPool 2×2", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 382, 580, 434, 580)

    # DS-Block 2 (64x16x16)
    draw_fmap_stack(ax, maps["b2"], 448, 494, 94, 170, 31, BLUE, "#164463", layers=4, dx=7.5, invert=True)
    ax.text(506, 758, r"$64 \times 16 \times 16$", fontsize=27, color=INK, ha="center", va="center", rotation=17)
    ax.text(506, 386, "DS-Block 2", fontsize=28, color=INK, ha="center")
    ax.text(506, 344, "MaxPool 2×2", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 588, 580, 640, 580)

    # DS-Block 3 (128x8x8)
    draw_fmap_stack(ax, maps["b3"], 654, 504, 88, 152, 28, ORANGE, "#6e2918", layers=4, dx=7.5, invert=True)
    ax.text(708, 758, r"$128 \times 8 \times 8$", fontsize=27, color=INK, ha="center", va="center", rotation=17)
    ax.text(708, 386, "DS-Block 3", fontsize=28, color=INK, ha="center")
    ax.text(708, 344, "MaxPool 2×2", fontsize=24, color=MUTED, ha="center")

    # GAP -> Flatten
    draw_arrow(ax, 788, 580, 910, 580)
    ax.text(849, 604, "GAP", fontsize=26, color=INK, ha="center")
    draw_vector_bar(ax, 934, 472, 24, 224, n_seg=10)
    ax.text(944, 738, "128", fontsize=27, color=INK, ha="center")
    ax.text(944, 386, "Flatten", fontsize=26, color=INK, ha="center")

    # Classification
    draw_arrow(ax, 974, 580, 1084, 580)
    ax.text(1029, 604, "Drop", fontsize=25, color=INK, ha="center")
    ax.text(1029, 538, "0.2", fontsize=25, color=MUTED, ha="center")
    draw_fc_bipartite(ax, 1106, 1344, 468, 692, 7, 6, r=9.8)
    ax.text(1106, 738, "128", fontsize=28, color=INK, ha="center")
    ax.text(1344, 738, "3,926", fontsize=28, color=INK, ha="center")
    ax.text(1225, 386, "Linear", fontsize=29, color=INK, ha="center")
    draw_arrow(ax, 1368, 580, 1460, 580)
    ax.add_patch(Rectangle((1482, 468), 28, 224, facecolor=SLATE, edgecolor="none", zorder=2))
    ax.text(1496, 386, "Scores", fontsize=28, color=INK, ha="center")

    # Enlarged Depthwise Separable Block zoom-out with larger real hook thumbnails
    ax.text(22, 256, "Depthwise Separable Block  (Real Hook Activations on DS-Block 1)",
            fontsize=35, fontweight="bold", fontstyle="italic", color=INK)
    yc, bh = 136, 104
    by = yc - bh / 2

    # 1. Input Feature Map
    draw_flat_thumb(ax, maps["dw_in"], 20, yc - 52, 104, GREEN_LIGHT, "#1c4d3c", invert=True)
    ax.text(72, 34, "Input Map", fontsize=26, color=INK, ha="center")
    draw_arrow(ax, 130, yc, 184, yc, lw=2.8)

    # Depthwise 3x3
    draw_rbox(ax, 188, by, 274, bh, "Depthwise 3×3\nGroups = C_in", BLUE_LIGHT, fontsize=26, edgecolor="#6ea2c7", lw=2.4)
    draw_arrow(ax, 468, yc, 522, yc, lw=2.8)

    # 2. Depthwise Output Map
    draw_flat_thumb(ax, maps["dw_out"], 528, yc - 52, 104, BLUE, "#164463", invert=True)
    ax.text(580, 34, "DW Output", fontsize=26, color="#255f87", ha="center")
    draw_arrow(ax, 638, yc, 692, yc, lw=2.8)

    # Pointwise 1x1
    draw_rbox(ax, 696, by, 266, bh, "Pointwise 1×1\nChannel Mix", ORANGE_LIGHT, fontsize=26, edgecolor="#da946d", lw=2.4)
    draw_arrow(ax, 968, yc, 1022, yc, lw=2.8)

    # 3. Pointwise Output Map
    draw_flat_thumb(ax, maps["pw_out"], 1028, yc - 52, 104, ORANGE, "#6e2918", invert=True)
    ax.text(1080, 34, "PW Output", fontsize=26, color="#934a27", ha="center")
    draw_arrow(ax, 1138, yc, 1192, yc, lw=2.8)

    # MaxPool 2x2 -> Block Output
    draw_rbox(ax, 1196, by, 188, bh, "MaxPool\n2×2", "#e3e8eb", fontsize=26, edgecolor="#9fb0b8", lw=2.2)
    draw_arrow(ax, 1390, yc, 1444, yc, lw=2.8)
    draw_flat_thumb(ax, maps["b1"], 1452, yc - 52, 104, GREEN, "#1c4d3c", invert=True)
    ax.text(1504, 34, "Output", fontsize=26, color=INK, ha="center")

    fig.savefig(OUT_DIR / "DS_CNN.svg", format="svg")
    fig.savefig(OUT_DIR / "DS_CNN.png", format="png", dpi=100)
    plt.close(fig)
    print("Saved DS_CNN.svg and .png with REAL hook feature maps")


def main():
    tie_gray, x = load_tie_gray_and_tensor()
    r_maps = extract_resnet_maps(x)
    d_maps = extract_dscnn_maps(x)
    build_resnet(tie_gray, r_maps)
    build_dscnn(tie_gray, d_maps)


if __name__ == "__main__":
    main()
