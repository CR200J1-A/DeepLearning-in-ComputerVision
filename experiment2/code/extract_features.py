"""使用冻结的 ImageNet 预训练 ResNet50（AMP 混合精度）提取并缓存全部 COCO 2017 图像的 2048 维 FP16 特征。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class ImageListDataset(Dataset):
    def __init__(self, records, coco_dir: Path, transform):
        self.records = records
        self.coco_dir = coco_dir
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        with Image.open(self.coco_dir / rec["file_name"]) as img:
            tensor = self.transform(img.convert("RGB"))
        return rec["image_id"], tensor


def build_resnet50_encoder(device):
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights)
    model.fc = nn.Identity()
    for p in model.parameters():
        p.requires_grad = False
    model.eval().to(device)
    return model


def extract_split(encoder, samples_path: Path, coco_dir: Path, out_path: Path, batch_size: int, num_workers: int, device):
    if out_path.is_file():
        print(f"[Skip] {out_path.name} already exists.", flush=True)
        return

    records = json.loads(samples_path.read_text(encoding="utf-8"))
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = ImageListDataset(records, coco_dir, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    n = len(records)
    features = torch.empty((n, 2048), dtype=torch.float16)
    image_ids = torch.empty((n,), dtype=torch.long)

    t0 = perf_counter()
    offset = 0
    with torch.no_grad():
        for batch_idx, (ids, imgs) in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                feats = encoder(imgs)
            bs = feats.shape[0]
            features[offset : offset + bs] = feats.to(torch.float16).cpu()
            image_ids[offset : offset + bs] = ids
            offset += bs
            if (batch_idx + 1) % 200 == 0 or offset == n:
                elapsed = perf_counter() - t0
                print(
                    f"  [{out_path.stem}] {offset}/{n} ({offset / n:.1%}) "
                    f"elapsed={elapsed:.1f}s ({offset / max(1e-6, elapsed):.1f} img/s)",
                    flush=True,
                )

    id_to_idx = {int(img_id): i for i, img_id in enumerate(image_ids.tolist())}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"image_ids": image_ids, "id_to_idx": id_to_idx, "features": features}, out_path)
    print(f"[Saved] {out_path} ({features.shape}, {out_path.stat().st_size / 1024**2:.1f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-dir", type=Path, default=Path(__file__).resolve().parents[1] / "dataset" / "coco2017")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "result" / "data")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "result" / "features")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = build_resnet50_encoder(device)
    print(f"ResNet50 frozen encoder ready on {device}, batch_size={args.batch_size}")

    for split in ("val", "test", "train"):
        extract_split(
            encoder,
            args.data_dir / f"{split}_samples.json",
            args.coco_dir,
            args.out_dir / f"{split}_features.pt",
            args.batch_size,
            args.workers,
            device,
        )


if __name__ == "__main__":
    main()
