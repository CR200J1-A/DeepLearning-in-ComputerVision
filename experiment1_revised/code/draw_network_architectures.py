"""Second-pass typography & spacing optimization for HOG_MLP, ResNet, and DS_CNN SVGs.
Canvas: 1600 x 840 pt (viewBox 0 0 1600 840) so fontsize maps 1:1 to exact pt/px scale.
Minimum font size strictly >= 24.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle, FancyArrowPatch
from matplotlib.transforms import Affine2D
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "report" / "figures" / "network_architectures"
TIE_PATH = ROOT / "dataset" / "handwritten" / "test" / "characters" / "铁" / "铁_001_r01_c02.png"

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

CW, CH = 1600.0, 860.0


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


def draw_rbox(ax, x, y, w, h, label, facecolor, fontsize=26, edgecolor="none", lw=1.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.5,rounding_size=8",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fontsize, color=INK, linespacing=1.18, zorder=4)


def draw_stack(ax, x, y, w, h, skew, color, layers=4, dx=7.0):
    for i in range(layers - 1, -1, -1):
        ox = x + i * dx
        pts = [(ox, y), (ox + w, y + skew), (ox + w, y + h + skew), (ox, y + h)]
        ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="white", linewidth=2.0, zorder=2))


def load_tie_image(size=64):
    im = ImageOps.contain(Image.open(TIE_PATH).convert("L"), (56, 56))
    canvas = Image.new("L", (size, size), 255)
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def draw_slanted_image(ax, arr_01, x, y, w, h, skew, bg_hex, ink_hex):
    pts = [(x, y), (x + w, y + skew), (x + w, y + h + skew), (x, y + h)]
    clip_poly = Polygon(pts, closed=True, facecolor=bg_hex, edgecolor="none", zorder=2)
    ax.add_patch(clip_poly)
    bg = np.array([int(bg_hex[i:i+2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255.0
    ink = np.array([int(ink_hex[i:i+2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255.0
    rgb = arr_01[..., None] * bg + (1.0 - arr_01[..., None]) * ink
    art = ax.imshow(rgb, extent=(0, w, 0, h), origin="upper", interpolation="bilinear", zorder=3)
    mat = np.array([[1.0, 0.0, x], [skew / w, 1.0, y], [0.0, 0.0, 1.0]])
    art.set_transform(Affine2D(mat) + ax.transData)
    art.set_clip_path(clip_poly)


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


def save_both(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.svg", format="svg")
    fig.savefig(OUT_DIR / f"{name}.png", format="png", dpi=100)
    plt.close(fig)
    print(f"Saved {name}.svg and .png")


def build_hog_mlp():
    fig, ax = new_canvas()
    tie = load_tie_image(64)
    gx = np.zeros_like(tie)
    gy = np.zeros_like(tie)
    gx[:, 1:-1] = tie[:, 2:] - tie[:, :-2]
    gy[1:-1, :] = tie[2:, :] - tie[:-2, :]
    mag = np.hypot(gx, gy)
    mag = 1.0 - np.clip(mag / (mag.max() + 1e-6), 0, 1)

    ax.text(22, 796, "Handcrafted Feature Extraction", fontsize=43, fontweight="bold", fontstyle="italic", color=INK)
    ax.text(1018, 796, "MLP Classification", fontsize=43, fontweight="bold", fontstyle="italic", color=INK)

    # Left gray panel (~62%)
    ax.add_patch(Rectangle((16, 232), 978, 532, facecolor=BG_PANEL, edgecolor="none", zorder=0))

    # 1. Input Image (1 x 64 x 64)
    draw_slanted_image(ax, tie, 40, 412, 114, 198, 36, GREEN_LIGHT, "#244c3f")
    ax.text(97, 704, r"$1 \times 64 \times 64$", fontsize=26, color=INK, ha="center", va="center", rotation=17)
    ax.text(97, 326, "Input Image", fontsize=28, color=INK, ha="center")
    ax.text(97, 286, "Grayscale", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 168, 520, 214, 520)

    # 2. Image Gradient (2 x 64 x 64)
    draw_slanted_image(ax, mag, 226, 412, 114, 198, 36, BLUE_LIGHT, "#1e4d6b")
    ax.text(283, 704, r"$2 \times 64 \times 64$", fontsize=26, color=INK, ha="center", va="center", rotation=17)
    ax.text(283, 326, "Gradient", fontsize=28, color=INK, ha="center")
    ax.text(283, 286, "Mag & Angle", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 354, 520, 398, 520)

    # 3. Orientation Histograms (8 x 8 x 9)
    hx, hy, hw, hh = 412, 420, 240, 192
    ax.add_patch(FancyBboxPatch((hx, hy), hw, hh, boxstyle="round,pad=0.3,rounding_size=8",
                                facecolor="#e6eef3", edgecolor="#9bb4c5", linewidth=2.0, zorder=2))
    angles = np.linspace(0, np.pi, 9, endpoint=False)
    cw_cell, ch_cell = hw / 3, hh / 3
    rng = np.random.default_rng(7)
    for r in range(3):
        for c in range(3):
            cx = hx + (c + 0.5) * cw_cell
            cy = hy + (r + 0.5) * ch_cell
            ax.add_patch(Rectangle((hx + c * cw_cell, hy + r * ch_cell), cw_cell, ch_cell,
                                   facecolor="none", edgecolor="#bdd0dc", linewidth=1.2, zorder=2))
            for a in angles:
                amp = 9.0 + 18.0 * rng.random()
                dx, dy = np.cos(a) * amp, np.sin(a) * amp
                ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color="#2a6085", linewidth=2.2, zorder=3)
    ax.text(hx + hw / 2, 690, r"$8 \times 8 \times 9$", fontsize=27, color=INK, ha="center", va="center")
    ax.text(hx + hw / 2, 326, "Histograms", fontsize=28, color=INK, ha="center")
    ax.text(hx + hw / 2, 286, "8×8, 9 bins", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 666, 520, 706, 520)

    # 4. Block Norm (7 x 7 x 36)
    draw_rbox(ax, 718, 434, 152, 164, "2×2 Block\nL2-Hys\nNorm", ORANGE_LIGHT, fontsize=25, edgecolor="#d9a07f", lw=2.0)
    ax.text(794, 690, r"$7 \times 7 \times 36$", fontsize=27, color=INK, ha="center", va="center")
    ax.text(794, 326, "Block Norm", fontsize=28, color=INK, ha="center")
    ax.text(794, 286, "Stride 1", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 882, 520, 916, 520)

    # 5. HOG Feature Vector (1,764)
    draw_vector_bar(ax, 926, 404, 24, 232, n_seg=10, color_a=ORANGE, color_b=ORANGE_LIGHT)
    ax.text(938, 690, "1,764", fontsize=27, color=INK, ha="center", va="center")
    ax.text(938, 326, "HOG", fontsize=27, color=INK, ha="center")
    ax.text(938, 286, "Feature", fontsize=24, color=MUTED, ha="center")

    # Right side: MLP Classification
    draw_arrow(ax, 962, 520, 1020, 520)
    draw_fc_bipartite(ax, 1036, 1200, 412, 628, 7, 6, r=9.2)
    draw_fc_bipartite(ax, 1200, 1364, 424, 616, 6, 5, r=9.2)
    draw_fc_bipartite(ax, 1364, 1510, 436, 604, 5, 5, r=9.2)

    ax.text(1036, 678, "1,764", fontsize=27, color=INK, ha="center")
    ax.text(1200, 678, "256", fontsize=27, color=INK, ha="center")
    ax.text(1364, 678, "128", fontsize=27, color=INK, ha="center")
    ax.text(1510, 678, "3,926", fontsize=27, color=INK, ha="center")

    ax.text(1118, 326, "BN+ReLU", fontsize=24, color=INK, ha="center")
    ax.text(1118, 286, "Drop (0.3)", fontsize=24, color=MUTED, ha="center")
    ax.text(1282, 326, "BN+ReLU", fontsize=24, color=INK, ha="center")
    ax.text(1282, 286, "Drop (0.2)", fontsize=24, color=MUTED, ha="center")
    ax.text(1437, 326, "Output", fontsize=26, color=INK, ha="center")

    draw_arrow(ax, 1524, 520, 1554, 520)
    ax.add_patch(Rectangle((1560, 412), 22, 216, facecolor=SLATE, edgecolor="none", zorder=2))
    ax.text(1560, 326, "Scores", fontsize=25, color=INK, ha="center")

    # Bottom summary banner
    ax.add_patch(FancyBboxPatch((16, 26), 1568, 174, boxstyle="round,pad=0.3,rounding_size=10",
                                facecolor="#fafbfb", edgecolor="#cbd5da", linewidth=2.0))
    ax.text(44, 150, "Gradient-based Feature Extraction + Fully Connected Classification",
            fontsize=34, fontweight="bold", fontstyle="italic", color=INK)
    labels = [
        ("HOG Descriptor\n(Fixed, 0 params)", ORANGE_LIGHT),
        ("Linear 1764 → 256\nBN + ReLU + Drop 0.3", BLUE_LIGHT),
        ("Linear 256 → 128\nBN + ReLU + Drop 0.2", BLUE_LIGHT),
        ("Linear 128 → 3926\nCross-Entropy Loss", GRAY_BOX),
    ]
    bw, bh, by = 326, 86, 44
    gap = 72
    sx0 = 44
    for i, (txt, col) in enumerate(labels):
        sx = sx0 + i * (bw + gap)
        draw_rbox(ax, sx, by, bw, bh, txt, col, fontsize=25)
        if i < len(labels) - 1:
            draw_arrow(ax, sx + bw + 8, by + bh / 2, sx + bw + gap - 8, by + bh / 2, lw=2.6)

    save_both(fig, "HOG_MLP")


def build_resnet():
    fig, ax = new_canvas()
    tie = load_tie_image(64)

    ax.text(22, 796, "Hierarchical Residual Feature Extraction", fontsize=42, fontweight="bold", fontstyle="italic", color=INK)
    ax.text(1042, 796, "Classification", fontsize=43, fontweight="bold", fontstyle="italic", color=INK)

    # Left gray panel (~62%)
    ax.add_patch(Rectangle((16, 258), 998, 506, facecolor=BG_PANEL, edgecolor="none", zorder=0))

    # Input
    draw_slanted_image(ax, tie, 38, 424, 102, 182, 34, GREEN_LIGHT, "#244c3f")
    ax.text(89, 696, r"$1 \times 64 \times 64$", fontsize=26, color=INK, ha="center", va="center", rotation=17)
    ax.text(89, 328, "Input", fontsize=28, color=INK, ha="center")

    draw_arrow(ax, 152, 520, 190, 520)

    # Stem (32 x 64 x 64)
    draw_stack(ax, 202, 424, 86, 182, 34, GREEN_LIGHT, layers=3, dx=6.5)
    ax.text(250, 696, r"$32 \times 64 \times 64$", fontsize=25, color=INK, ha="center", va="center", rotation=17)
    ax.text(250, 328, "Stem", fontsize=28, color=INK, ha="center")
    ax.text(250, 286, "3×3 Conv", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 316, 520, 354, 520)

    # Stage 1 (32 x 32 x 32)
    draw_stack(ax, 366, 430, 84, 172, 32, GREEN, layers=4, dx=6.5)
    ax.text(416, 696, r"$32 \times 32 \times 32$", fontsize=25, color=INK, ha="center", va="center", rotation=17)
    ax.text(416, 328, "Stage 1", fontsize=28, color=INK, ha="center")
    ax.text(416, 286, "2× ResBlk", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 488, 520, 526, 520)

    # Stage 2 (64 x 16 x 16)
    draw_stack(ax, 538, 438, 80, 158, 29, BLUE, layers=4, dx=6.5)
    ax.text(586, 696, r"$64 \times 16 \times 16$", fontsize=25, color=INK, ha="center", va="center", rotation=17)
    ax.text(586, 328, "Stage 2", fontsize=28, color=INK, ha="center")
    ax.text(586, 286, "2× ResBlk", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 656, 520, 694, 520)

    # Stage 3 (128 x 8 x 8)
    draw_stack(ax, 706, 446, 76, 144, 27, ORANGE, layers=4, dx=6.5)
    ax.text(752, 696, r"$128 \times 8 \times 8$", fontsize=25, color=INK, ha="center", va="center", rotation=17)
    ax.text(752, 328, "Stage 3", fontsize=28, color=INK, ha="center")
    ax.text(752, 286, "2× ResBlk", fontsize=24, color=MUTED, ha="center")

    # GAP -> Flatten
    draw_arrow(ax, 822, 520, 916, 520)
    ax.text(869, 544, "GAP", fontsize=26, color=INK, ha="center")
    draw_vector_bar(ax, 934, 412, 24, 224, n_seg=10)
    ax.text(944, 680, "128", fontsize=27, color=INK, ha="center")
    ax.text(944, 328, "Flatten", fontsize=26, color=INK, ha="center")

    # Right side: Classification
    draw_arrow(ax, 974, 520, 1084, 520)
    ax.text(1029, 544, "Drop", fontsize=25, color=INK, ha="center")
    ax.text(1029, 478, "0.2", fontsize=25, color=MUTED, ha="center")

    draw_fc_bipartite(ax, 1106, 1344, 408, 632, 7, 6, r=9.8)
    ax.text(1106, 680, "128", fontsize=28, color=INK, ha="center")
    ax.text(1344, 680, "3,926", fontsize=28, color=INK, ha="center")
    ax.text(1225, 328, "Linear", fontsize=29, color=INK, ha="center")

    draw_arrow(ax, 1368, 520, 1460, 520)
    ax.add_patch(Rectangle((1482, 408), 28, 224, facecolor=SLATE, edgecolor="none", zorder=2))
    ax.text(1496, 328, "Scores", fontsize=28, color=INK, ha="center")

    # Bottom zoom-out: Residual Block
    ax.text(22, 200, "Residual Block  (Identity / Projection Shortcut)",
            fontsize=35, fontweight="bold", fontstyle="italic", color=INK)
    yc, bh = 128, 64
    by = yc - bh / 2

    ax.text(54, yc, r"$x$", fontsize=32, color=INK, ha="center", va="center")
    draw_arrow(ax, 78, yc, 148, yc, lw=2.8)

    # Shortcut branch
    ax.plot([112, 112], [yc, 36], color=INK, linewidth=2.8, zorder=2)
    ax.plot([112, 344], [36, 36], color=INK, linewidth=2.8, zorder=2)
    draw_rbox(ax, 348, 8, 628, 56, "Identity  |  AvgPool 2×2 → 1×1 Conv → BN", "#e8eef2",
              fontsize=24, edgecolor="#9fb3bf", lw=2.0)
    ax.plot([980, 1126], [36, 36], color=INK, linewidth=2.8, zorder=2)
    draw_arrow(ax, 1126, 36, 1126, yc - 29, lw=2.8)

    # Main branch
    draw_rbox(ax, 152, by, 210, bh, "Conv 3×3 (s)", GREEN, fontsize=27)
    draw_arrow(ax, 368, yc, 410, yc, lw=2.6)
    draw_rbox(ax, 414, by, 108, bh, "BN", BLUE_LIGHT, fontsize=27)
    draw_arrow(ax, 528, yc, 570, yc, lw=2.6)
    draw_rbox(ax, 574, by, 128, bh, "ReLU", ORANGE_LIGHT, fontsize=27)
    draw_arrow(ax, 708, yc, 750, yc, lw=2.6)
    draw_rbox(ax, 754, by, 186, bh, "Conv 3×3", GREEN, fontsize=27)
    draw_arrow(ax, 946, yc, 988, yc, lw=2.6)
    draw_rbox(ax, 992, by, 100, bh, "BN", BLUE_LIGHT, fontsize=27)

    # Sum node
    ax.add_patch(Circle((1126, yc), 26, facecolor="white", edgecolor=INK, linewidth=3.0, zorder=4))
    ax.text(1126, yc + 1, "+", fontsize=38, color=INK, ha="center", va="center", zorder=5)
    ax.text(1126, yc + 46, r"$F(x)+x$", fontsize=27, color=INK, ha="center")

    draw_arrow(ax, 1156, yc, 1228, yc, lw=2.8)
    draw_rbox(ax, 1232, by, 142, bh, "ReLU", ORANGE_LIGHT, fontsize=27)
    draw_arrow(ax, 1380, yc, 1456, yc, lw=2.8)
    ax.text(1522, yc, "Output", fontsize=29, color=INK, ha="center", va="center")

    save_both(fig, "ResNet")


def build_dscnn():
    fig, ax = new_canvas()
    tie = load_tie_image(64)

    ax.text(22, 796, "Hierarchical Feature Extraction", fontsize=43, fontweight="bold", fontstyle="italic", color=INK)
    ax.text(1042, 796, "Classification", fontsize=43, fontweight="bold", fontstyle="italic", color=INK)

    # Left gray panel (~62%)
    ax.add_patch(Rectangle((16, 258), 998, 506, facecolor=BG_PANEL, edgecolor="none", zorder=0))

    # Input
    draw_slanted_image(ax, tie, 44, 422, 112, 196, 36, GREEN_LIGHT, "#244c3f")
    ax.text(100, 698, r"$1 \times 64 \times 64$", fontsize=27, color=INK, ha="center", va="center", rotation=17)
    ax.text(100, 328, "Input", fontsize=29, color=INK, ha="center")

    draw_arrow(ax, 172, 520, 224, 520)

    # DS-Block 1 (32 x 32 x 32)
    draw_stack(ax, 238, 426, 98, 186, 34, GREEN, layers=4, dx=7.5)
    ax.text(298, 698, r"$32 \times 32 \times 32$", fontsize=27, color=INK, ha="center", va="center", rotation=17)
    ax.text(298, 328, "DS-Block 1", fontsize=28, color=INK, ha="center")
    ax.text(298, 286, "MaxPool 2×2", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 382, 520, 434, 520)

    # DS-Block 2 (64 x 16 x 16)
    draw_stack(ax, 448, 434, 94, 170, 31, BLUE, layers=4, dx=7.5)
    ax.text(506, 698, r"$64 \times 16 \times 16$", fontsize=27, color=INK, ha="center", va="center", rotation=17)
    ax.text(506, 328, "DS-Block 2", fontsize=28, color=INK, ha="center")
    ax.text(506, 286, "MaxPool 2×2", fontsize=24, color=MUTED, ha="center")

    draw_arrow(ax, 588, 520, 640, 520)

    # DS-Block 3 (128 x 8 x 8)
    draw_stack(ax, 654, 444, 88, 152, 28, ORANGE, layers=4, dx=7.5)
    ax.text(708, 698, r"$128 \times 8 \times 8$", fontsize=27, color=INK, ha="center", va="center", rotation=17)
    ax.text(708, 328, "DS-Block 3", fontsize=28, color=INK, ha="center")
    ax.text(708, 286, "MaxPool 2×2", fontsize=24, color=MUTED, ha="center")

    # GAP -> Flatten
    draw_arrow(ax, 788, 520, 910, 520)
    ax.text(849, 544, "GAP", fontsize=26, color=INK, ha="center")
    draw_vector_bar(ax, 934, 412, 24, 224, n_seg=10)
    ax.text(944, 680, "128", fontsize=27, color=INK, ha="center")
    ax.text(944, 328, "Flatten", fontsize=26, color=INK, ha="center")

    # Right side: Classification
    draw_arrow(ax, 974, 520, 1084, 520)
    ax.text(1029, 544, "Drop", fontsize=25, color=INK, ha="center")
    ax.text(1029, 478, "0.2", fontsize=25, color=MUTED, ha="center")

    draw_fc_bipartite(ax, 1106, 1344, 408, 632, 7, 6, r=9.8)
    ax.text(1106, 680, "128", fontsize=28, color=INK, ha="center")
    ax.text(1344, 680, "3,926", fontsize=28, color=INK, ha="center")
    ax.text(1225, 328, "Linear", fontsize=29, color=INK, ha="center")

    draw_arrow(ax, 1368, 520, 1460, 520)
    ax.add_patch(Rectangle((1482, 408), 28, 224, facecolor=SLATE, edgecolor="none", zorder=2))
    ax.text(1496, 328, "Scores", fontsize=28, color=INK, ha="center")

    # Bottom zoom-out: Depthwise Separable Block
    ax.text(22, 200, "Depthwise Separable Block  (Spatial Filtering + Channel Mixing)",
            fontsize=35, fontweight="bold", fontstyle="italic", color=INK)
    yc, bh = 114, 86
    by = yc - bh / 2

    ax.text(60, yc, "Input", fontsize=27, color=INK, ha="center", va="center")
    draw_arrow(ax, 104, yc, 146, yc, lw=2.6)

    draw_rbox(ax, 150, by, 194, bh, "Conv 3×3\nBN + ReLU", GREEN, fontsize=24)
    draw_arrow(ax, 350, yc, 392, yc, lw=2.5)

    draw_rbox(ax, 396, by, 268, bh, "Depthwise 3×3\nGroups = C_in", BLUE_LIGHT, fontsize=24, edgecolor="#6ea2c7", lw=2.2)
    draw_arrow(ax, 670, yc, 712, yc, lw=2.5)

    draw_rbox(ax, 716, by, 156, bh, "BN +\nReLU", GRAY_BOX, fontsize=24)
    draw_arrow(ax, 878, yc, 920, yc, lw=2.5)

    draw_rbox(ax, 924, by, 256, bh, "Pointwise 1×1\nChannel Mix", ORANGE_LIGHT, fontsize=24, edgecolor="#da946d", lw=2.2)
    draw_arrow(ax, 1186, yc, 1228, yc, lw=2.5)

    draw_rbox(ax, 1232, by, 192, bh, "MaxPool\n2×2", "#e3e8eb", fontsize=24, edgecolor="#9fb0b8", lw=2.0)
    draw_arrow(ax, 1430, yc, 1474, yc, lw=2.6)
    ax.text(1532, yc, "Output", fontsize=27, color=INK, ha="center", va="center")

    # Bracket labels
    ax.plot([396, 664], [52, 52], color="#3f82b0", linewidth=2.4)
    ax.text(530, 22, "Spatial Filtering", fontsize=24, color="#255f87", ha="center")
    ax.plot([924, 1180], [52, 52], color="#c46c42", linewidth=2.4)
    ax.text(1052, 22, "Channel Mixing", fontsize=24, color="#934a27", ha="center")

    save_both(fig, "DS_CNN")


if __name__ == "__main__":
    build_hog_mlp()
    build_resnet()
    build_dscnn()
