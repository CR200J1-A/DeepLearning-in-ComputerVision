"""整页手写汉字自动字块检测与端到端识别评估脚本（IoU >= 0.5 精确率/召回率 + 框旁标注）。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision import transforms

import train_cnn
from train_dscnn_v2 import DepthwiseSeparableCNNV2
from train_resnet2 import SmallResNetV2

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
HANDWRITTEN_DIR = EXPERIMENT_DIR / "dataset" / "handwritten"
DEFAULT_OUT_DIR = EXPERIMENT_DIR / "result" / "PAGE_EVAL"

MODEL_SPECS = [
    (
        "BasicCNN",
        lambda n, d: train_cnn.BasicCNN(n, d),
        EXPERIMENT_DIR / "result" / "CNN_BASIC_20261201_195831" / "run_config.json",
    ),
    (
        "SmallResNetV2",
        lambda n, d: SmallResNetV2(n, d),
        EXPERIMENT_DIR / "result" / "RESNET_V2_20261205_174434" / "run_config.json",
    ),
    (
        "DS-CNN",
        lambda n, d: DepthwiseSeparableCNNV2(n, d),
        EXPERIMENT_DIR / "result" / "DSCNN_V2_20261206_163455_239438" / "run_config.json",
    ),
]


def _segments_1d(active: np.ndarray, min_gap: int, min_len: int):
    """在一维布尔掩码中提取连续区间，自动桥接小于 min_gap 的间隙。"""
    mask = active.copy()
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            j = i
            while j < n and not mask[j]:
                j += 1
            if i > 0 and j < n and (j - i) < min_gap:
                mask[i:j] = True
            i = j
        else:
            i += 1
    segs = []
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if (j - i) >= min_len:
                segs.append((i, j))
            i = j
        else:
            i += 1
    return segs


def detect_character_boxes(image: Image.Image, ink_thresh: int = 180):
    """通用投影字块检测器：无需预设行列数，自动定位整页手写字符边界框。"""
    gray = np.array(image.convert("L"))
    ink = gray < ink_thresh
    # 屏蔽扫描边缘 20px 阴影
    ink[:20, :] = False
    ink[-20:, :] = False
    ink[:, :20] = False
    ink[:, -20:] = False

    row_proj = ink.sum(axis=1)
    # 桥接字符内部横画间的微小垂直间隙（如“二”“三”）
    row_segs = _segments_1d(row_proj >= 5, min_gap=14, min_len=16)

    # 若存在行间笔画轻微粘连导致行高异常偏大，则迭代在中间投影谷底处切分
    heights = [y2 - y1 for y1, y2 in row_segs]
    if heights:
        med_h = float(np.median(heights))
        refined_rows = []
        queue = list(row_segs)
        while queue:
            y1, y2 = queue.pop(0)
            if (y2 - y1) > 1.65 * med_h:
                m1 = y1 + max(1, (y2 - y1) // 4)
                m2 = y1 + 3 * (y2 - y1) // 4
                if m2 > m1:
                    split_y = m1 + int(np.argmin(row_proj[m1:m2]))
                    if split_y > y1 + 15 and y2 - split_y > 15:
                        queue.insert(0, (split_y + 1, y2))
                        queue.insert(0, (y1, split_y))
                        continue
            refined_rows.append((y1, y2))
        row_segs = refined_rows

    boxes = []
    for y1, y2 in row_segs:
        row_ink = ink[y1:y2, :]
        col_proj = row_ink.sum(axis=0)
        # 桥接字内左右微小空白（<= 10px），过滤噪点
        col_segs = _segments_1d(col_proj >= 1, min_gap=11, min_len=5)
        for x1, x2 in col_segs:
            cell = ink[y1:y2, x1:x2]
            if cell.sum() < 15:
                continue
            ys, xs = np.where(cell)
            bx1 = int(x1 + xs.min())
            bx2 = int(x1 + xs.max() + 1)
            by1 = int(y1 + ys.min())
            by2 = int(y1 + ys.max() + 1)
            boxes.append([bx1, by1, bx2, by2])
    return boxes


def compute_iou(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def match_boxes(pred_boxes, gt_items, iou_thresh: float = 0.5):
    """按 IoU 从高到低进行一对一贪心匹配。"""
    pairs = []
    for pi, pb in enumerate(pred_boxes):
        for gi, gt in enumerate(gt_items):
            iou = compute_iou(pb, gt["bbox"])
            if iou >= iou_thresh:
                pairs.append((iou, pi, gi))
    pairs.sort(reverse=True, key=lambda x: x[0])

    matched_p = {}
    matched_g = set()
    for iou, pi, gi in pairs:
        if pi not in matched_p and gi not in matched_g:
            matched_p[pi] = (gi, iou)
            matched_g.add(gi)

    tp = len(matched_p)
    fp = len(pred_boxes) - tp
    fn = len(gt_items) - tp
    precision = tp / len(pred_boxes) if pred_boxes else 0.0
    recall = tp / len(gt_items) if gt_items else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    mean_iou = float(np.mean([v[1] for v in matched_p.values()])) if matched_p else 0.0
    return {
        "gt_count": len(gt_items),
        "pred_count": len(pred_boxes),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": mean_iou,
        "matched_p": matched_p,
        "matched_g": matched_g,
    }


def load_model_from_config(factory, cfg_path: Path, device):
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    class_to_idx = cfg["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    ckpt = torch.load(cfg["best_model"], map_location="cpu", weights_only=True)
    model = factory(len(class_to_idx), cfg["config"]["dropout"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    tf = transforms.Compose([
        train_cnn.Letterbox(cfg["config"]["image_size"]),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    return model, idx_to_class, tf


def render_page_predictions(image: Image.Image, pred_boxes, preds, match_info, gt_items, out_path: Path):
    vis = image.convert("RGB")
    draw = ImageDraw.Draw(vis)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\simhei.ttf", 28)
    except OSError:
        font = ImageFont.load_default()

    matched_p = match_info["matched_p"]
    for pi, (bx1, by1, bx2, by2) in enumerate(pred_boxes):
        pred_char, prob = preds[pi]
        if pi in matched_p:
            gi, _ = matched_p[pi]
            is_correct = pred_char == gt_items[gi]["label"]
            color = (30, 150, 60) if is_correct else (220, 40, 40)
        else:
            color = (230, 130, 20)
        draw.rectangle([bx1, by1, bx2, by2], outline=color, width=3)
        draw.text((bx1, max(0, by1 - 30)), f"{pred_char}", fill=color, font=font)

    # 裁剪至书写主体区域便于报告排版展示
    xs1 = min(b[0] for b in pred_boxes)
    ys1 = min(b[1] for b in pred_boxes)
    xs2 = max(b[2] for b in pred_boxes)
    ys2 = max(b[3] for b in pred_boxes)
    crop = vis.crop((max(0, xs1 - 40), max(0, ys1 - 45), min(vis.width, xs2 + 40), min(vis.height, ys2 + 40)))
    crop.save(out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handwritten-dir", type=Path, default=HANDWRITTEN_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary_rows = []
    full_report = {}

    for split in ("val", "test"):
        ann = json.loads((args.handwritten_dir / f"{split}_annotations.json").read_text(encoding="utf-8"))
        img_path = args.handwritten_dir / ann["image"]
        page_img = Image.open(img_path).convert("L")
        pred_boxes = detect_character_boxes(page_img)
        match_info = match_boxes(pred_boxes, ann["items"], iou_thresh=args.iou_thresh)

        print(
            f"[{split}] gt={match_info['gt_count']}, pred={match_info['pred_count']}, "
            f"TP={match_info['tp']}, FP={match_info['fp']}, FN={match_info['fn']}, "
            f"Precision={match_info['precision']:.2%}, Recall={match_info['recall']:.2%}, "
            f"meanIoU={match_info['mean_iou']:.4f}"
        )

        split_res = {
            "detection": {k: v for k, v in match_info.items() if k not in ("matched_p", "matched_g")},
            "models": {},
        }

        for model_name, factory, cfg_path in MODEL_SPECS:
            model, idx_to_class, tf = load_model_from_config(factory, cfg_path, device)
            preds = []
            with torch.inference_mode():
                for bx1, by1, bx2, by2 in pred_boxes:
                    crop = page_img.crop((max(0, bx1 - 2), max(0, by1 - 2), min(page_img.width, bx2 + 2), min(page_img.height, by2 + 2)))
                    x = tf(crop).unsqueeze(0).to(device)
                    probs = model(x).softmax(dim=1)[0]
                    p_idx = int(probs.argmax().item())
                    preds.append((idx_to_class[p_idx], float(probs[p_idx].item())))

            # 统计检出匹配框上的分类准确率 & 端到端全页召回识别率
            cls_correct = sum(
                1 for pi, (gi, _) in match_info["matched_p"].items()
                if preds[pi][0] == ann["items"][gi]["label"]
            )
            det_cls_acc = cls_correct / match_info["tp"] if match_info["tp"] else 0.0
            e2e_recall = cls_correct / match_info["gt_count"] if match_info["gt_count"] else 0.0
            e2e_precision = cls_correct / match_info["pred_count"] if match_info["pred_count"] else 0.0

            vis_name = f"{split}_{model_name}_annotated.png"
            render_page_predictions(page_img, pred_boxes, preds, match_info, ann["items"], args.output_dir / vis_name)

            split_res["models"][model_name] = {
                "matched_tp": match_info["tp"],
                "cls_correct_on_matched": cls_correct,
                "detected_cls_accuracy": det_cls_acc,
                "end_to_end_recall": e2e_recall,
                "end_to_end_precision": e2e_precision,
                "annotated_image": vis_name,
            }
            summary_rows.append([
                split, model_name, match_info["gt_count"], match_info["pred_count"], match_info["tp"],
                f"{match_info['precision']:.4f}", f"{match_info['recall']:.4f}", f"{match_info['mean_iou']:.4f}",
                cls_correct, f"{det_cls_acc:.4f}", f"{e2e_recall:.4f}",
            ])
            print(
                f"  -> {model_name}: matched_cls_acc={cls_correct}/{match_info['tp']} ({det_cls_acc:.2%}), "
                f"e2e_recall={e2e_recall:.2%}"
            )

        full_report[split] = split_res

    (args.output_dir / "page_eval_metrics.json").write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.output_dir / "page_eval_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "split", "model", "gt_count", "pred_count", "tp",
            "det_precision", "det_recall", "mean_iou",
            "cls_correct_on_matched", "detected_cls_accuracy", "end_to_end_recall",
        ])
        writer.writerows(summary_rows)
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
