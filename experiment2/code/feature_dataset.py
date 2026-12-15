"""Read and validate sharded feature caches without loading the entire cache."""
import json
from collections import OrderedDict
from pathlib import Path
import torch


def load_shard(path, dim=2048):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    ids, features = obj["image_ids"], obj["features"]
    ids = [int(i) for i in ids]
    if features.dtype != torch.float32 or features.ndim != 2 or tuple(features.shape) != (len(ids), dim):
        raise ValueError(f"Invalid feature shape or dtype: {path}")
    if not torch.isfinite(features).all().item() or len(set(ids)) != len(ids):
        raise ValueError(f"Non-finite features or duplicate IDs: {path}")
    return ids, features


def scan_cache(directory, expected_ids=None):
    index = {}
    for path in sorted(Path(directory).glob("features_*.pt")):
        ids, _ = load_shard(path)
        for row, image_id in enumerate(ids):
            if image_id in index or (expected_ids is not None and image_id not in expected_ids):
                raise ValueError(f"Duplicate or unexpected image ID {image_id} in {path}")
            index[image_id] = (path.name, row)
    return index


class FeatureDataset:
    """Query by COCO image ID; keep at most max_cached_shards in memory."""
    def __init__(self, directory, max_cached_shards=2):
        self.directory = Path(directory)
        self.index = scan_cache(self.directory)
        self.max_cached_shards = max(1, max_cached_shards)
        self._shards = OrderedDict()
    def __len__(self):
        return len(self.index)
    def __contains__(self, image_id):
        return int(image_id) in self.index
    def __getitem__(self, image_id):
        name, row = self.index[int(image_id)]
        if name not in self._shards:
            self._shards[name] = load_shard(self.directory / name)[1]
            if len(self._shards) > self.max_cached_shards:
                self._shards.popitem(last=False)
        self._shards.move_to_end(name)
        return self._shards[name][row].clone()
