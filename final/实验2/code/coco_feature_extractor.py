"""COCO image selection and robust image loading."""
import hashlib
import json
import random
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def selected_images(config, split, base):
    spec = config["splits"][split]
    ann = (base / spec["annotations"]).resolve()
    image_dir = (base / spec["images"]).resolve()
    with ann.open(encoding="utf-8-sig") as f:
        data = json.load(f)
    captioned = {int(a["image_id"]) for a in data["annotations"]}
    images = {}
    for im in data["images"]:
        i = int(im["id"])
        if i in captioned:
            if i in images and images[i] != im["file_name"]:
                raise ValueError(f"Conflicting image ID: {i}")
            images[i] = im["file_name"]
    ids = sorted(images)
    split_file = config.get("split_ids")
    selection = spec.get("selection", "all")
    if split_file:
        with (base / split_file).open(encoding="utf-8-sig") as f:
            requested = set(map(int, json.load(f)[f"{split}_image_ids"]))
        missing = requested - images.keys()
        if missing:
            raise ValueError(f"{len(missing)} split IDs are absent from annotations")
        ids = [i for i in ids if i in requested]
    elif selection in ("train", "test"):
        count = config["holdout_size"]
        if count > len(ids):
            raise ValueError("holdout_size exceeds captioned image count")
        held = set(random.Random(config["seed"]).sample(ids, count))
        ids = [i for i in ids if (i in held) == (selection == "test")]
    elif selection != "all":
        raise ValueError(f"Unknown selection: {selection}")
    return [(i, str(image_dir / images[i])) for i in ids], ann


class CocoImages(Dataset):
    def __init__(self, records, transform):
        self.records, self.transform = records, transform
    def __len__(self):
        return len(self.records)
    def __getitem__(self, index):
        image_id, path = self.records[index]
        try:
            with Image.open(path) as im:
                return image_id, self.transform(im.convert("RGB")), None
        except (OSError, ValueError, SyntaxError) as exc:
            return image_id, None, f"{path}: {exc}"


def collate(batch):
    import torch
    valid = [(i, img) for i, img, err in batch if err is None]
    errors = [(i, err) for i, img, err in batch if err is not None]
    return [i for i, _ in valid], torch.stack([x for _, x in valid]) if valid else None, errors
