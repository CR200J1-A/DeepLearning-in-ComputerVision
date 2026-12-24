"""Extract resumable, indexed, float32 ResNet50 feature shards."""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from coco_feature_extractor import CocoImages, collate, selected_images, sha256
from feature_dataset import scan_cache
from resnet_encoder import ResNetEncoder

HERE = Path(__file__).resolve().parent


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=HERE / "configs/feature_extraction.yaml")
    p.add_argument("--split", required=True, choices=("train", "val", "test"))
    for name in ("batch_size", "num_workers", "image_size", "shard_size"):
        p.add_argument("--" + name, "--" + name.replace("_", "-"), type=int)
    p.add_argument("--precision", choices=("fp32", "fp16", "bf16"))
    p.add_argument("--weights", choices=("IMAGENET1K_V1", "IMAGENET1K_V2"))
    p.add_argument("--limit", type=int, help="Use only the first N selected images; use a separate cache for experiments")
    p.add_argument("--cache-root", type=Path)
    args = p.parse_args()
    config_path = args.config.resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    base = config_path.parent
    for key in ("batch_size", "num_workers", "image_size", "shard_size", "precision", "weights"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if min(cfg["batch_size"], cfg["image_size"], cfg["shard_size"]) <= 0 or cfg["num_workers"] < 0 or (args.limit is not None and args.limit <= 0):
        p.error("Sizes and limit must be positive; num_workers must be nonnegative")
    records, ann = selected_images(cfg, args.split, base)
    if args.limit is not None:
        records = records[:args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = cfg["precision"] if device.type == "cuda" else "fp32"
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support BF16; select fp16 or fp32")
    root = args.cache_root.resolve() if args.cache_root else (base / cfg["cache_root"]).resolve()
    out = root / args.split
    out.mkdir(parents=True, exist_ok=True)
    encoder = ResNetEncoder(cfg["weights"])
    transform = encoder.weights.transforms(crop_size=cfg["image_size"])
    expected_ids = {i for i, _ in records}
    ids_hash = hashlib.sha256(",".join(str(i) for i, _ in records).encode()).hexdigest()
    signature = {"model": "torchvision.resnet50", "weights": cfg["weights"], "weights_url": encoder.weights.url,
                 "torch_version": torch.__version__, "torchvision_version": __import__("torchvision").__version__,
                 "feature_dim": 2048, "feature_dtype": "float32", "inference_precision": precision,
                 "preprocessing": {"rgb": True, "crop_size": cfg["image_size"], "resize_size": list(transform.resize_size),
                                   "interpolation": str(transform.interpolation), "mean": transform.mean, "std": transform.std,
                                   "antialias": transform.antialias},
                 "split": args.split, "annotation_sha256": sha256(ann), "selected_ids_sha256": ids_hash,
                 "image_directory": str(Path(cfg["splits"][args.split]["images"]) if not records else Path(records[0][1]).parent)}
    metadata_path = out / "metadata.json"
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        if old["signature"] != signature:
            raise RuntimeError(f"Cache configuration differs: {out}. Use a new --cache-root or remove the old cache explicitly.")
    elif list(out.glob("features_*.pt")):
        raise RuntimeError(f"Shards exist without metadata: {out}; refusing to mix caches")
    else:
        atomic_json(metadata_path, {"signature": signature, "status": "in_progress", "created_at": datetime.now(timezone.utc).isoformat()})
    index = scan_cache(out, expected_ids)
    failed_path = out / "errors.json"
    failures = json.loads(failed_path.read_text(encoding="utf-8")) if failed_path.exists() else {}
    for image_id in index:
        failures.pop(str(image_id), None)
    remaining = [(i, path) for i, path in records if i not in index]
    loader = DataLoader(CocoImages(remaining, transform), batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg["num_workers"], pin_memory=device.type == "cuda", collate_fn=collate)
    encoder.to(device)
    start = time.perf_counter()
    initial = len(index)
    batch_ids, batch_features = [], []
    shard_no = max((int(p.stem.split("_")[-1]) for p in out.glob("features_*.pt")), default=-1) + 1
    def flush():
        nonlocal batch_ids, batch_features, shard_no
        if not batch_ids:
            return
        features = torch.cat(batch_features)
        if features.shape != (len(batch_ids), 2048) or not torch.isfinite(features).all():
            raise ValueError("Encoder produced invalid features")
        path = out / f"features_{shard_no:05d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save({"image_ids": batch_ids, "features": features}, tmp)
        os.replace(tmp, path)
        for row, image_id in enumerate(batch_ids):
            index[image_id] = (path.name, row)
            failures.pop(str(image_id), None)
        shard_no += 1
        batch_ids, batch_features = [], []
        atomic_json(failed_path, failures)
    bar = tqdm(loader, desc=f"{args.split} ({device}, {precision})", unit="batch")
    try:
        for ids, images, errors in bar:
            for image_id, error in errors:
                failures[str(image_id)] = error
            if images is not None:
                with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=precision != "fp32", dtype=torch.float16 if precision == "fp16" else torch.bfloat16):
                    features = encoder(images.to(device, non_blocking=device.type == "cuda")).float().cpu()
                batch_ids.extend(ids)
                batch_features.append(features)
                if len(batch_ids) >= cfg["shard_size"]:
                    flush()
                del images, features
            elapsed = max(time.perf_counter() - start, 1e-9)
            done = len(index) + len(batch_ids)
            gpu = f"{torch.cuda.memory_allocated()/1024**2:.0f}MB" if device.type == "cuda" else "CPU"
            bar.set_postfix(done=f"{done}/{len(records)}", failed=len(failures), rate=f"{(done-initial)/elapsed:.1f}/s", gpu=gpu)
        flush()
    finally:
        bar.close()
        atomic_json(failed_path, failures)
    elapsed = time.perf_counter() - start
    index = scan_cache(out, expected_ids)
    atomic_json(out / "index.json", {str(i): [name, row] for i, (name, row) in index.items()})
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    stats = {"total_images": len(records), "successful_images": len(index), "failed_images": len(failures),
             "shards": len(list(out.glob("features_*.pt"))), "elapsed_seconds_this_run": elapsed,
             "newly_extracted_this_run": len(index)-initial,
             "seconds_per_new_image": elapsed / (len(index)-initial) if len(index)>initial else None,
             "images_per_second": (len(index)-initial)/elapsed if elapsed else None,
             "updated_at": datetime.now(timezone.utc).isoformat()}
    metadata.update({"status": "complete" if len(index) == len(records) else "partial", **stats})
    atomic_json(metadata_path, metadata)
    report_path = root / "feature_extraction_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    report[args.split] = stats
    atomic_json(report_path, report)
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
