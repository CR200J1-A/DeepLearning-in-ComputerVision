import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from extract_features import build_resnet50_encoder
from models import LSTMCaptioning, VanillaRNNCaptioning

BASE_DIR = Path(r"D:\MyProgarm\DeepLearning in ComputerVision\experiment2")
SELF_DIR = BASE_DIR / "self_captured"
DATA_DIR = BASE_DIR / "result" / "data"
CKPT_DIR = BASE_DIR / "result" / "checkpoints"

PAD_IDX = 0
START_IDX = 2
END_IDX = 3


def init_structure() -> None:
    """Create empty self_captured folders and header-only captions.csv without fake data."""
    (SELF_DIR / "val").mkdir(parents=True, exist_ok=True)
    (SELF_DIR / "test").mkdir(parents=True, exist_ok=True)
    csv_path = SELF_DIR / "captions.csv"
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "filename", "caption_1", "caption_2"])
    print(f"Initialized self_captured interface at {SELF_DIR}")


def run_batch_inference(split: str) -> None:
    img_dir = SELF_DIR / split
    img_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
    if not img_files:
        print(f"No images found in {img_dir}. Place real images there before running inference.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(DATA_DIR / "vocab.json", "r", encoding="utf-8") as f:
        itos = json.load(f)["itos"]

    encoder = build_resnet50_encoder(device)
    tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    rnn_ckpt = torch.load(CKPT_DIR / "rnn_best.pt", map_location=device, weights_only=False)
    rnn = VanillaRNNCaptioning(len(itos), 256, 512, 2048, PAD_IDX).to(device).eval()
    rnn.load_state_dict(rnn_ckpt["model_state"])

    lstm_ckpt = torch.load(CKPT_DIR / "lstm_best.pt", map_location=device, weights_only=False)
    lstm = LSTMCaptioning(len(itos), 256, 512, 2048, PAD_IDX).to(device).eval()
    lstm.load_state_dict(lstm_ckpt["model_state"])

    out_csv = BASE_DIR / "result" / f"self_captured_{split}_predictions.csv"
    rows = []
    with torch.no_grad():
        for p in img_files:
            img = Image.open(p).convert("RGB")
            x = tfm(img).unsqueeze(0).to(device)
            feat = encoder(x).squeeze(0)
            rnn_ids = rnn.greedy_decode(feat, START_IDX, END_IDX, max_len=30)
            lstm_ids = lstm.greedy_decode(feat, START_IDX, END_IDX, max_len=30)
            rnn_str = " ".join(itos[i] for i in rnn_ids if i not in (PAD_IDX, START_IDX, END_IDX))
            lstm_str = " ".join(itos[i] for i in lstm_ids if i not in (PAD_IDX, START_IDX, END_IDX))
            rows.append({"filename": p.name, "rnn_caption": rnn_str, "lstm_caption": lstm_str})

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "rnn_caption", "lstm_caption"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} predictions to {out_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-only", action="store_true")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    init_structure()
    if not args.init_only:
        run_batch_inference(args.split)


if __name__ == "__main__":
    main()
