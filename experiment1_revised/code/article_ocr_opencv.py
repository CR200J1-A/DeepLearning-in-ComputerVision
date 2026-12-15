"""End-to-end Handwritten Article Recognition using OpenCV segmentation + SmallResNet (3,926 classes).

Steps:
1. OpenCV preprocessing & adaptive Gaussian binarization.
2. Horizontal projection line detection + vertical projection character segmentation
   (with radical merging and touching-character valley splitting).
3. Detection evaluation (IoU >= 0.5 Precision, Recall, F1) against manual annotations.
4. Recognition with SmallResNet (both zero-shot epoch 21 and fine-tuned on hand_val for test page).
5. Save annotated visual outputs, recognized article text, and metrics JSON.
"""
import copy
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader

from train_full import HAND, ROOT, HandwrittenDataset, SmallResNet, make_transform

RESNET_CKPT = ROOT / "result/remote_20261212_2255/resnet/result/resnet/20261212_230023/resnet/best.pt"
OUT_DIR = ROOT / "result/article_ocr"
FONT_PATH = "C:/Windows/Fonts/msyh.ttc"


def imread_unicode(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img_bgr: np.ndarray) -> None:
    ext = path.suffix
    ok, enc = cv2.imencode(ext, img_bgr)
    if ok:
        enc.tofile(str(path))


def iou_box(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-9)


def match_boxes(pred_boxes, gt_boxes, iou_thr=0.5):
    pairs = []
    for pi, pb in enumerate(pred_boxes):
        for gi, gb in enumerate(gt_boxes):
            v = iou_box(pb, gb)
            if v >= iou_thr:
                pairs.append((v, pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g, matches = set(), set(), []
    for v, pi, gi in pairs:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            matches.append((pi, gi, v))
    tp = len(matches)
    prec = tp / max(len(pred_boxes), 1)
    rec = tp / max(len(gt_boxes), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return matches, {"tp": tp, "pred": len(pred_boxes), "gt": len(gt_boxes), "precision": prec, "recall": rec, "f1": f1}


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        return levenshtein(b, a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def find_runs(mask: np.ndarray, min_len: int = 1):
    runs = []
    in_run = False
    start = 0
    for i, v in enumerate(mask):
        if v and not in_run:
            start = i
            in_run = True
        elif not v and in_run:
            if i - start >= min_len:
                runs.append([start, i])
            in_run = False
    if in_run and len(mask) - start >= min_len:
        runs.append([start, len(mask)])
    return runs


def detect_chars_opencv(img_bgr: np.ndarray):
    """Detect text lines and character bounding boxes using OpenCV."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    # Remove tiny isolated specks
    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    clean = np.zeros_like(bw)
    for i in range(1, num_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= 18:
            clean[lbls == i] = 255

    # Horizontal projection to find lines (ignore 2% left/right borders to avoid scan edges)
    h, w_img = clean.shape
    margin_x = max(10, int(w_img * 0.02))
    h_proj = (clean[:, margin_x : w_img - margin_x] > 0).sum(axis=1)
    h_thr = max(8, int(w_img * 0.010))
    raw_lines = find_runs(h_proj >= h_thr, min_len=12)
    lines = [r for r in raw_lines if (r[1] - r[0]) >= 18]

    # Split any vertically merged double/triple lines at minimum-ink horizontal valleys
    if lines:
        med_lh0 = float(np.percentile([y2 - y1 for y1, y2 in lines], 40))
        split_lines = []
        for y1, y2 in lines:
            lh = y2 - y1
            if lh > med_lh0 * 1.55:
                k = max(2, int(round(lh / med_lh0)))
                cuts = [y1]
                for part in range(1, k):
                    target = y1 + int(lh * part / k)
                    lo = max(cuts[-1] + 15, target - int(med_lh0 * 0.30))
                    hi = min(y2 - 15, target + int(med_lh0 * 0.30))
                    if lo < hi:
                        cuts.append(lo + int(np.argmin(h_proj[lo:hi])))
                cuts.append(y2)
                for a, b in zip(cuts[:-1], cuts[1:]):
                    if b - a >= 18:
                        split_lines.append([a, b])
            else:
                split_lines.append([y1, y2])
        lines = split_lines

    # Estimate typical line height & char width
    med_lh = float(np.median([y2 - y1 for y1, y2 in lines])) if lines else 40.0
    all_lines_boxes = []
    for y1, y2 in lines:
        y1_p = max(0, y1 - 2)
        y2_p = min(clean.shape[0], y2 + 2)
        strip = clean[y1_p:y2_p, margin_x : w_img - margin_x]
        v_proj = (strip > 0).sum(axis=0)
        segs = find_runs(v_proj >= 1, min_len=2)
        if not segs:
            continue

        # Step 1: merge broken left-right radical fragments if gap is small and merged width <= target
        est_w = med_lh * 0.92
        merged = [segs[0]]
        for s in segs[1:]:
            prev = merged[-1]
            gap = s[0] - prev[1]
            comb_w = s[1] - prev[0]
            if gap <= max(6, int(med_lh * 0.24)) and comb_w <= est_w * 1.18:
                prev[1] = s[1]
            else:
                merged.append(s)

        # Step 2: split wide touching characters at minimum-ink valley
        final_segs = []
        for x1, x2 in merged:
            w = x2 - x1
            if w > est_w * 1.38:
                k = max(2, int(round(w / est_w)))
                cuts = [x1]
                for part in range(1, k):
                    target = x1 + int(w * part / k)
                    lo = max(cuts[-1] + 8, target - int(est_w * 0.28))
                    hi = min(x2 - 8, target + int(est_w * 0.28))
                    if lo < hi:
                        best_x = lo + int(np.argmin(v_proj[lo:hi]))
                        cuts.append(best_x)
                cuts.append(x2)
                for a, b in zip(cuts[:-1], cuts[1:]):
                    final_segs.append([a, b])
            else:
                final_segs.append([x1, x2])

        # Step 3: tighten box bounds around foreground pixels (offset back by margin_x)
        row_boxes = []
        for x1, x2 in final_segs:
            cell = strip[:, x1:x2]
            ys, xs = np.where(cell > 0)
            if len(xs) < 12:
                continue
            bx1 = int(margin_x + x1 + xs.min())
            bx2 = int(margin_x + x1 + xs.max() + 1)
            by1 = int(y1_p + ys.min())
            by2 = int(y1_p + ys.max() + 1)
            # Filter thin vertical noise lines or tiny dots
            if (bx2 - bx1) >= 4 and (by2 - by1) >= 4 and (len(xs) >= 22):
                row_boxes.append([bx1, by1, bx2, by2])
        if row_boxes:
            all_lines_boxes.append(row_boxes)

    return all_lines_boxes, clean


def load_gt(json_path: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    punct = set("，。、！？；：,.!?;:")
    items = []
    for s in data["shapes"]:
        lbl = s["label"].strip()
        if not lbl or lbl in punct:
            continue
        (x1, y1), (x2, y2) = s["points"]
        box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        items.append({"label": lbl, "box": box, "group_id": s.get("group_id", 0)})
    return items


@torch.no_grad()
def recognize_boxes(model, gray_img: np.ndarray, line_boxes, idx_to_class, tfm, device):
    model.eval()
    flat_boxes = [b for row in line_boxes for b in row]
    tensors = []
    for x1, y1, x2, y2 in flat_boxes:
        crop = Image.fromarray(gray_img[y1:y2, x1:x2])
        tensors.append(tfm(crop))
    batch = torch.stack(tensors).to(device)
    preds = []
    for i in range(0, len(batch), 256):
        logits = model(batch[i : i + 256])
        top1 = logits.argmax(dim=1).cpu().tolist()
        preds.extend(top1)
    pred_chars = [idx_to_class[p] for p in preds]

    lines_text = []
    cursor = 0
    for row in line_boxes:
        n = len(row)
        lines_text.append("".join(pred_chars[cursor : cursor + n]))
        cursor += n
    return flat_boxes, pred_chars, lines_text


def finetune_resnet_on_hand_val(base_model, class_to_idx, device, epochs=15, lr=1e-4):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    m = copy.deepcopy(base_model).to(device)
    ds = HandwrittenDataset(HAND / "validation/characters", class_to_idx, make_transform(64, True))
    loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    m.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(m(x), y)
            loss.backward()
            opt.step()
    m.eval()
    return m


def render_annotated(img_bgr: np.ndarray, boxes, pred_chars, match_correct_map: dict[int, bool], out_path: Path):
    vis = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(vis)
    font = ImageFont.truetype(FONT_PATH, 16)
    for i, ((x1, y1, x2, y2), ch) in enumerate(zip(boxes, pred_chars)):
        ok = match_correct_map.get(i, None)
        if ok is True:
            color = (30, 150, 70)
        elif ok is False:
            color = (220, 40, 40)
        else:
            color = (30, 110, 210)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        draw.text((x1, max(0, y1 - 18)), ch, font=font, fill=color, stroke_width=1, stroke_fill="white")
    vis.save(out_path)


def run_page(name: str, img_path: Path, gt_json: Path, models: dict, idx_to_class, tfm, device):
    img_bgr = imread_unicode(img_path)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    t0 = time.perf_counter()
    line_boxes, _ = detect_chars_opencv(img_bgr)
    det_ms = (time.perf_counter() - t0) * 1000.0

    gt_items = load_gt(gt_json)
    gt_boxes = [it["box"] for it in gt_items]
    flat_boxes = [b for row in line_boxes for b in row]
    matches, det_metrics = match_boxes(flat_boxes, gt_boxes, iou_thr=0.5)

    # Ground-truth full text (without punctuation)
    gt_by_row = {}
    for it in gt_items:
        gt_by_row.setdefault(it["group_id"], []).append((it["box"][0], it["label"]))
    gt_lines = ["".join(ch for _, ch in sorted(v)) for _, v in sorted(gt_by_row.items())]
    gt_full = "".join(gt_lines)

    page_res = {"detection_iou05": det_metrics, "detect_ms": round(det_ms, 2), "gt_lines": gt_lines, "recognizers": {}}
    for mname, model in models.items():
        if device.type == "cuda":
            torch.cuda.synchronize()
        tr0 = time.perf_counter()
        boxes, pred_chars, pred_lines = recognize_boxes(model, gray, line_boxes, idx_to_class, tfm, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        rec_ms = (time.perf_counter() - tr0) * 1000.0

        match_correct_map = {}
        matched_correct = 0
        for pi, gi, _ in matches:
            ok = (pred_chars[pi] == gt_items[gi]["label"])
            match_correct_map[pi] = ok
            if ok:
                matched_correct += 1
        pred_full = "".join(pred_lines)
        cer = levenshtein(pred_full, gt_full) / max(len(gt_full), 1)
        matched_acc = matched_correct / max(len(matches), 1)

        page_res["recognizers"][mname] = {
            "matched_correct": matched_correct,
            "matched_total": len(matches),
            "matched_top1_acc": round(matched_acc, 4),
            "cer": round(cer, 4),
            "recognize_ms": round(rec_ms, 2),
            "total_ms": round(det_ms + rec_ms, 2),
            "pred_lines": pred_lines,
        }

        if mname == "SmallResNet_FT" or (name == "validation" and mname == "SmallResNet_ZS"):
            render_annotated(img_bgr, boxes, pred_chars, match_correct_map, OUT_DIR / f"{name}_annotated_ocr.png")
            (OUT_DIR / f"{name}_recognition.txt").write_text("\n".join(pred_lines) + "\n", encoding="utf-8")

    return page_res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(RESNET_CKPT, map_location=device, weights_only=True)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    base_model = SmallResNet(len(class_to_idx)).to(device).eval()
    base_model.load_state_dict(ckpt["model_state_dict"])

    ft_model = finetune_resnet_on_hand_val(base_model, class_to_idx, device, epochs=15, lr=1e-4)
    tfm = make_transform(64, False)

    val_res = run_page(
        "validation",
        HAND / "validation/validation_source.jpg",
        HAND / "validation/validation_source.json",
        {"SmallResNet_ZS": base_model},
        idx_to_class,
        tfm,
        device,
    )
    test_res = run_page(
        "test",
        HAND / "test/source.jpg",
        HAND / "test/source.json",
        {"SmallResNet_ZS": base_model, "SmallResNet_FT": ft_model},
        idx_to_class,
        tfm,
        device,
    )

    summary = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "validation": val_res, "test": test_res}
    (OUT_DIR / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== VALIDATION PAGE ===")
    print("Det:", val_res["detection_iou05"], f"({val_res['detect_ms']} ms)")
    print("ZS :", {k: v for k, v in val_res["recognizers"]["SmallResNet_ZS"].items() if k != "pred_lines"})
    print("=== TEST PAGE ===")
    print("Det:", test_res["detection_iou05"], f"({test_res['detect_ms']} ms)")
    for k, v in test_res["recognizers"].items():
        print(f"{k}:", {kk: vv for kk, vv in v.items() if kk != "pred_lines"})


if __name__ == "__main__":
    main()
