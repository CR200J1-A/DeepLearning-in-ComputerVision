"""Verify a completed or partial feature cache."""
import argparse
import json
from pathlib import Path
from feature_dataset import scan_cache

HERE = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=HERE / "configs/feature_extraction.yaml")
    p.add_argument("--split", choices=("train", "val", "test"), required=True)
    p.add_argument("--cache-root", type=Path)
    args = p.parse_args()
    cfgpath = args.config.resolve()
    cfg = json.loads(cfgpath.read_text(encoding="utf-8-sig"))
    root = args.cache_root.resolve() if args.cache_root else (cfgpath.parent / cfg["cache_root"]).resolve()
    directory = root / args.split
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    index = scan_cache(directory)
    stored = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    reconstructed = {str(i): [name, row] for i, (name, row) in index.items()}
    failures = json.loads((directory / "errors.json").read_text(encoding="utf-8"))
    if stored != reconstructed:
        raise ValueError("Stored index differs from cache shards")
    if meta["successful_images"] != len(index) or meta["shards"] != len(list(directory.glob("features_*.pt"))):
        raise ValueError("Metadata counts do not match the shards")
    if meta["failed_images"] != len(failures) or set(failures) & set(stored):
        raise ValueError("Failed-image log is inconsistent")
    if len(index) + len(failures) != meta["total_images"]:
        raise ValueError("Cache does not account for all selected images")
    print(f"Verified {len(index)} unique image features, {meta['shards']} shards, {len(failures)} failures; status={meta['status']}")

if __name__ == "__main__":
    main()
