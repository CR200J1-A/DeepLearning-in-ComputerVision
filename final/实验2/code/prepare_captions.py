"""Align MS COCO 2017 captions with the existing ResNet50 feature cache splits,
verify zero image-ID leakage, build the train-only vocabulary (min_freq=2),
and save encoded datasets to result/data/.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import torch

BASE = Path(r"D:\MyProgarm\DeepLearning in ComputerVision\experiment2")
ANN_DIR = BASE / "dataset/coco2017/annotations"
FEAT_DIR = BASE / "result/features/resnet50"
OUT_DIR = BASE / "result/data"

TOKEN_RE = re.compile(r"[a-z0-9]+")
SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<START>", "<END>"]
PAD_IDX, UNK_IDX, START_IDX, END_IDX = 0, 1, 2, 3
MIN_FREQ = 2
MAX_LEN = 30


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


def load_cached_ids(split: str):
    idx_path = FEAT_DIR / split / "index.json"
    raw = json.loads(idx_path.read_text(encoding="utf-8"))
    return sorted(int(k) for k in raw.keys())


def load_coco_annotations(json_path: Path):
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    id_to_file = {int(img["id"]): img["file_name"] for img in raw["images"]}
    id_to_caps = defaultdict(list)
    for ann in raw["annotations"]:
        id_to_caps[int(ann["image_id"])].append(ann["caption"].strip())
    return id_to_file, id_to_caps


def encode_caption(tokens, word2idx, max_len=MAX_LEN):
    # Truncate body to max_len tokens, wrap with <START> and <END>
    # Total tensor length = max_len + 2 (so input len = max_len + 1, target len = max_len + 1)
    body = [word2idx.get(tok, UNK_IDX) for tok in tokens[:max_len]]
    seq = [START_IDX] + body + [END_IDX]
    pad_len = (max_len + 2) - len(seq)
    if pad_len > 0:
        seq.extend([PAD_IDX] * pad_len)
    return seq


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ids = load_cached_ids("train")
    val_ids = load_cached_ids("val")
    test_ids = load_cached_ids("test")

    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    assert len(train_set & test_set) == 0, "Overlap between train and test!"
    assert len(val_set & test_set) == 0, "Overlap between val and test!"
    assert len(train_set & val_set) == 0, "Overlap between train and val!"

    tr_files, tr_caps = load_coco_annotations(ANN_DIR / "captions_train2017.json")
    va_files, va_caps = load_coco_annotations(ANN_DIR / "captions_val2017.json")

    # Build train-only vocabulary
    word_freq = Counter()
    train_caption_count = 0
    for img_id in train_ids:
        for cap in tr_caps[img_id]:
            word_freq.update(tokenize(cap))
            train_caption_count += 1

    kept_words = sorted([w for w, c in word_freq.items() if c >= MIN_FREQ])
    itos = SPECIAL_TOKENS + kept_words
    stoi = {w: i for i, w in enumerate(itos)}

    vocab_obj = {
        "itos": itos,
        "stoi": stoi,
        "pad_idx": PAD_IDX,
        "unk_idx": UNK_IDX,
        "start_idx": START_IDX,
        "end_idx": END_IDX,
        "min_freq": MIN_FREQ,
        "max_len": MAX_LEN,
        "raw_train_tokens": len(word_freq),
        "vocab_size": len(itos),
    }
    (OUT_DIR / "vocab.json").write_text(
        json.dumps(vocab_obj, ensure_ascii=False), encoding="utf-8"
    )

    def build_split_pack(split_name, ids, files_map, caps_map, folder_prefix):
        img_ids_list = []
        encoded_seqs = []
        raw_by_img = {}
        for img_id in ids:
            caps = caps_map[img_id]
            raw_by_img[str(img_id)] = {
                "file_name": f"{folder_prefix}/{files_map[img_id]}",
                "captions": caps,
            }
            for cap in caps:
                toks = tokenize(cap)
                img_ids_list.append(img_id)
                encoded_seqs.append(encode_caption(toks, stoi, MAX_LEN))

        pack = {
            "image_ids": torch.tensor(img_ids_list, dtype=torch.int64),
            "sequences": torch.tensor(encoded_seqs, dtype=torch.int32),
            "unique_image_ids": ids,
        }
        torch.save(pack, OUT_DIR / f"{split_name}_captions.pt")
        (OUT_DIR / f"{split_name}_refs.json").write_text(
            json.dumps(raw_by_img, ensure_ascii=False), encoding="utf-8"
        )
        return len(ids), len(img_ids_list)

    n_tr_img, n_tr_cap = build_split_pack("train", train_ids, tr_files, tr_caps, "train2017")
    n_va_img, n_va_cap = build_split_pack("val", val_ids, va_files, va_caps, "val2017")
    n_te_img, n_te_cap = build_split_pack("test", test_ids, tr_files, tr_caps, "train2017")

    (OUT_DIR / "split_ids.json").write_text(
        json.dumps(
            {
                "seed": 42,
                "train_image_ids": train_ids,
                "val_image_ids": val_ids,
                "test_image_ids": test_ids,
            }
        ),
        encoding="utf-8",
    )

    summary = {
        "seed": 42,
        "min_freq": MIN_FREQ,
        "max_len": MAX_LEN,
        "raw_train_tokens": len(word_freq),
        "vocab_size": len(itos),
        "train_images": n_tr_img,
        "train_captions": n_tr_cap,
        "val_images": n_va_img,
        "val_captions": n_va_cap,
        "test_images": n_te_img,
        "test_captions": n_te_cap,
        "zero_overlap_verified": True,
    }
    (OUT_DIR / "splits_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
