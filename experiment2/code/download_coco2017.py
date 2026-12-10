"""从 COCO 官方源下载并解压 MS COCO 2017（train2017、val2017、annotations_trainval2017）。"""

import argparse
from pathlib import Path
from time import perf_counter
import urllib.request
import zipfile

COCO_FILES = [
    (
        "annotations_trainval2017.zip",
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        "annotations/captions_train2017.json",
    ),
    (
        "val2017.zip",
        "http://images.cocodataset.org/zips/val2017.zip",
        "val2017",
    ),
    (
        "train2017.zip",
        "http://images.cocodataset.org/zips/train2017.zip",
        "train2017",
    ),
]


def download_with_resume(url: str, dest: Path, chunk_size: int = 4 * 1024 * 1024):
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0

    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        total = int(resp.headers.get("Content-Length", 0))

    if total and existing == total:
        print(f"[Skip Download] {dest.name} already complete ({total / 1024**3:.2f} GB)", flush=True)
        return

    headers = {"Range": f"bytes={existing}-"} if existing > 0 and total and existing < total else {}
    mode = "ab" if headers else "wb"
    if not headers:
        existing = 0

    req = urllib.request.Request(url, headers=headers)
    t0 = perf_counter()
    last_log = t0
    downloaded = existing
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open(mode) as f:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            now = perf_counter()
            if now - last_log >= 10.0 or (total and downloaded == total):
                pct = (downloaded / total * 100.0) if total else 0.0
                speed = (downloaded - existing) / max(1e-6, now - t0) / (1024 * 1024)
                print(
                    f"  {dest.name}: {downloaded / 1024**2:.1f} / {total / 1024**2:.1f} MB "
                    f"({pct:.1f}%) @ {speed:.1f} MB/s",
                    flush=True,
                )
                last_log = now


def extract_zip(zip_path: Path, out_dir: Path, marker: Path):
    if marker.exists():
        print(f"[Skip Extract] {marker} already exists.", flush=True)
        return
    print(f"[Extracting] {zip_path.name} -> {out_dir} ...", flush=True)
    t0 = perf_counter()
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print(f"[Extracted] {zip_path.name} in {perf_counter() - t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coco-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dataset" / "coco2017",
    )
    parser.add_argument("--keep-zips", action="store_true", default=True)
    args = parser.parse_args()

    zip_dir = args.coco_dir / "zips"
    for zip_name, url, marker_rel in COCO_FILES:
        marker = args.coco_dir / marker_rel
        if marker.exists():
            print(f"[Ready] {marker_rel} already exists.", flush=True)
            continue
        zip_path = zip_dir / zip_name
        download_with_resume(url, zip_path)
        extract_zip(zip_path, args.coco_dir, marker)
        if not args.keep_zips and zip_path.exists():
            zip_path.unlink()

    train_cnt = len(list((args.coco_dir / "train2017").glob("*.jpg")))
    val_cnt = len(list((args.coco_dir / "val2017").glob("*.jpg")))
    print(f"[COCO 2017 Ready] train2017={train_cnt} images, val2017={val_cnt} images", flush=True)


if __name__ == "__main__":
    main()
