"""Regenerate own_samples figure as a tight, large 2x3 grid with minimal whitespace between photos."""
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

base = Path(r"D:\MyProgarm\DeepLearning in ComputerVision\experiment2")
meta = json.loads((base / "dataset/own/captions.json").read_text(encoding="utf-8-sig"))
info = {im["id"]: im for im in meta["images"]}
cap1 = {}
for a in meta["annotations"]:
    cap1.setdefault(a["image_id"], a["caption"])

sel = [2, 5, 6, 14, 17, 29]
fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.2), dpi=200)
for ax, iid in zip(axes.flat, sel):
    im_meta = info[iid]
    im = Image.open(base / "dataset/own" / im_meta["file_name"])
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    target = 1.42
    if w / h > target:
        nw = int(h * target)
        left = (w - nw) // 2
        im = im.crop((left, 0, left + nw, h))
    else:
        nh = int(w / target)
        top = (h - nh) // 2
        im = im.crop((0, top, w, top + nh))
    im = im.resize((710, 500), Image.LANCZOS)
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    title = f"{im_meta['file_name']} [{im_meta['category']} / {im_meta['difficulty']}]"
    wrapped = "\n".join(textwrap.wrap(cap1[iid], width=42))
    ax.text(
        0.0, -0.02, f"{title}\n{wrapped}",
        transform=ax.transAxes,
        va="top", ha="left", fontsize=8.0, color="#1f2328", linespacing=1.18,
    )

plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.11, wspace=0.015, hspace=0.26)
out = base / "report/figures/own_samples_2x3.png"
plt.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03, facecolor="white")
print("Saved", out, Image.open(out).size)
