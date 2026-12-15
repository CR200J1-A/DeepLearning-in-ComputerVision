"""Generate PointNet++ style DS-CNN architecture diagram matching smallresnet.svg."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle, FancyArrowPatch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "report" / "figures"

BG_GRAY = "#f0f1f1"
INK = "#19252d"
GREEN_LIGHT = "#addbc9"
GREEN = "#8fcfb6"
BLUE = "#6bb2e2"
CORAL = "#ee7d63"
SLATE = "#7e8f97"
SLATE_LIGHT = "#b5c1c6"
BN_BLUE = "#b8d9eb"
RELU_PEACH = "#f7c4a5"
POOL_GRAY = "#d5dce0"


def draw_stack(ax, x, y, w, h, skew, color, layers=4, dx=2.8):
    for i in range(layers - 1, -1, -1):
        ox = x + i * dx
        pts = [
            (ox, y),
            (ox + w, y + skew),
            (ox + w, y + h + skew),
            (ox, y + h),
        ]
        ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="white", linewidth=0.9))


def draw_glyph_card(ax, x, y, w, h, skew):
    from matplotlib.transforms import Affine2D
    from PIL import ImageOps

    tie_path = ROOT / "dataset/handwritten/test/characters/铁/铁_001_r01_c02.png"
    im = ImageOps.contain(Image.open(tie_path).convert("L"), (56, 56))
    canvas = Image.new("L", (64, 64), 255)
    canvas.paste(im, ((64 - im.width) // 2, (64 - im.height) // 2))
    g = np.asarray(canvas, dtype=np.float32) / 255.0  # 1=bg, 0=ink

    bg = np.array([0xAD, 0xDB, 0xC9], dtype=np.float32) / 255.0
    ink = np.array([0x24, 0x4C, 0x3F], dtype=np.float32) / 255.0
    rgb = g[..., None] * bg + (1.0 - g[..., None]) * ink

    # Map unit square -> slanted parallelogram (x, y) to (x+w, y+h+skew)
    pts = [(x, y), (x + w, y + skew), (x + w, y + h + skew), (x, y + h)]
    clip_poly = Polygon(pts, closed=True, facecolor=GREEN_LIGHT, edgecolor="none")
    ax.add_patch(clip_poly)

    img_artist = ax.imshow(
        rgb,
        extent=(0, w, 0, h),
        origin="upper",
        interpolation="bilinear",
        zorder=2,
    )
    # Apply shear + translate in data coordinates
    shear_slope = skew / w
    mat = np.array([[1.0, 0.0, x], [shear_slope, 1.0, y], [0.0, 0.0, 1.0]])
    img_artist.set_transform(Affine2D(mat) + ax.transData)
    img_artist.set_clip_path(clip_poly)


def arrow(ax, x1, y1, x2, y2, lw=1.25):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=2.8",
            color=INK, linewidth=lw, mutation_scale=1.0,
        )
    )


def box(ax, x, y, w, h, text, facecolor, fontsize=9.8):
    rect = Rectangle((x, y), w, h, facecolor=facecolor, edgecolor="none")
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=INK, fontfamily="serif")


def main():
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    plt.rcParams["font.family"] = "serif"

    fig = plt.figure(figsize=(10.35, 5.15), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 745)
    ax.set_ylim(0, 370)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Section titles
    ax.text(10, 344, "Hierarchical feature extraction", fontsize=14.5, fontweight="bold", fontstyle="italic", color=INK)
    ax.text(500, 344, "Classification", fontsize=14.5, fontweight="bold", fontstyle="italic", color=INK)

    # Gray background panel
    ax.add_patch(Rectangle((6, 114), 482, 214, facecolor=BG_GRAY, edgecolor="none"))

    # Input card
    draw_glyph_card(ax, 20, 178, 52, 92, 18)
    ax.text(44, 304, "1 × 64 × 64", fontsize=10.5, color=INK, ha="center", va="center", rotation=19)

    # Stage 1: Separable block 1
    arrow(ax, 82, 229, 108, 229)
    draw_stack(ax, 120, 178, 48, 92, 18, GREEN, layers=4, dx=3.2)
    ax.text(149, 152, "Separable 1", fontsize=10.5, color=INK, ha="center")

    # Stage 2: Separable block 2
    arrow(ax, 186, 229, 212, 229)
    draw_stack(ax, 224, 178, 48, 92, 18, BLUE, layers=4, dx=3.2)
    ax.text(253, 152, "Separable 2", fontsize=10.5, color=INK, ha="center")

    # Stage 3: Separable block 3
    arrow(ax, 290, 229, 316, 229)
    draw_stack(ax, 328, 178, 48, 92, 18, CORAL, layers=4, dx=3.2)
    ax.text(357, 152, "Separable 3", fontsize=10.5, color=INK, ha="center")

    # GAP -> Flatten vector
    arrow(ax, 396, 229, 444, 229)
    ax.text(419, 240, "GAP", fontsize=10.2, color=INK, ha="center")

    # Flatten vector bar (128)
    bar_x, bar_y, bar_w, bar_h = 452, 176, 8.5, 102
    n_seg = 10
    sh = bar_h / n_seg
    for i in range(n_seg):
        c = SLATE if i % 2 == 0 else SLATE_LIGHT
        ax.add_patch(Rectangle((bar_x, bar_y + i * sh), bar_w, sh, facecolor=c, edgecolor="white", linewidth=0.8))
    ax.text(bar_x + bar_w / 2, 152, "Flatten", fontsize=10.5, color=INK, ha="center")

    # Dropout -> Linear
    arrow(ax, 468, 229, 514, 229)
    ax.text(491, 240, "Dropout", fontsize=9.6, color=INK, ha="center")

    # Bipartite FC network (128 -> 3,926)
    x_l, x_r = 524, 628
    ys_l = np.linspace(177, 279, 9)
    ys_r = np.linspace(183, 273, 8)
    for y1 in ys_l:
        for y2 in ys_r:
            ax.plot([x_l, x_r], [y1, y2], color="#596870", linewidth=0.55, alpha=0.82, zorder=1)
    for y in ys_l:
        ax.add_patch(Circle((x_l, y), 4.6, facecolor="white", edgecolor=INK, linewidth=1.0, zorder=2))
    for y in ys_r:
        ax.add_patch(Circle((x_r, y), 4.6, facecolor="white", edgecolor=INK, linewidth=1.0, zorder=2))
    ax.text(x_l, 294, "128", fontsize=10.5, color=INK, ha="center")
    ax.text(x_r, 294, "3,926", fontsize=10.5, color=INK, ha="center")
    ax.text((x_l + x_r) / 2, 152, "Linear", fontsize=10.5, color=INK, ha="center")

    # Scores bar
    arrow(ax, 640, 229, 672, 229)
    ax.add_patch(Rectangle((682, 176), 11, 102, facecolor=SLATE, edgecolor="none"))
    ax.text(687.5, 152, "Scores", fontsize=10.5, color=INK, ha="center")

    # Bottom section: Separable block zoom-out
    ax.text(10, 88, "Separable block", fontsize=12.5, fontweight="bold", fontstyle="italic", color=INK)
    yc = 44
    bh = 24
    by = yc - bh / 2

    ax.text(28, yc, "Input", fontsize=10.5, color=INK, ha="center", va="center")
    arrow(ax, 48, yc, 72, yc, lw=1.15)

    blocks = [
        (74, 68, "3×3 Conv", GREEN),
        (158, 52, "BN+ReLU", BN_BLUE),
        (226, 78, "DW 3×3 Conv", GREEN),
        (320, 52, "BN+ReLU", BN_BLUE),
        (388, 78, "PW 1×1 Conv", CORAL),
        (482, 52, "BN+ReLU", RELU_PEACH),
        (550, 74, "MaxPool 2×2", POOL_GRAY),
    ]
    for i, (bx, bw, label, col) in enumerate(blocks):
        box(ax, bx, by, bw, bh, label, col, fontsize=9.1)
        if i < len(blocks) - 1:
            nx = blocks[i + 1][0]
            arrow(ax, bx + bw + 2, yc, nx - 2, yc, lw=1.05)

    arrow(ax, 626, yc, 662, yc, lw=1.15)
    ax.text(686, yc, "Output", fontsize=10.5, color=INK, ha="center", va="center")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "dscnn.svg", format="svg")
    fig.savefig(FIG_DIR / "dscnn.png", format="png", dpi=200)
    plt.close(fig)
    print("Saved dscnn.svg and dscnn.png")


if __name__ == "__main__":
    main()
