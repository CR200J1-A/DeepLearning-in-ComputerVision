"""解析 MS COCO 2017 标注，按要求划分 Train/Val/Test（seed=42），并从训练集构建词表（min_freq=2）。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

SPECIAL_TOKENS = {"<PAD>": 0, "<UNK>": 1, "<START>": 2, "<END>": 3}
TOKEN_PATTERN = re.compile(r"\w+")


def tokenize(text: str):
    return TOKEN_PATTERN.findall(text.lower())


def load_captions(json_path: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    id_to_file = {img["id"]: img["file_name"] for img in data["images"]}
    caps_by_id = defaultdict(list)
    for ann in data["annotations"]:
        caps_by_id[ann["image_id"]].append(ann["caption"].strip())
    return id_to_file, caps_by_id


def build_vocab(train_ids, caps_by_id, min_freq: int = 2):
    counter = Counter()
    for img_id in train_ids:
        for cap in caps_by_id[img_id]:
            counter.update(tokenize(cap))

    itos = [tok for tok, _ in sorted(SPECIAL_TOKENS.items(), key=lambda x: x[1])]
    for word, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
        if freq >= min_freq:
            itos.append(word)
    stoi = {tok: idx for idx, tok in enumerate(itos)}
    return {"stoi": stoi, "itos": itos, "min_freq": min_freq, "total_raw_tokens": len(counter)}


def encode_split(img_ids, id_to_file, caps_by_id, stoi, img_subdir: str):
    unk_id = SPECIAL_TOKENS["<UNK>"]
    records = []
    for img_id in img_ids:
        raw_caps = caps_by_id[img_id]
        tok_caps = []
        tok_strs = []
        for cap in raw_caps:
            toks = tokenize(cap)
            tok_strs.append(" ".join(toks))
            tok_caps.append([stoi.get(t, unk_id) for t in toks])
        records.append({
            "image_id": int(img_id),
            "file_name": f"{img_subdir}/{id_to_file[img_id]}",
            "raw_captions": raw_caps,
            "tokenized_captions": tok_strs,
            "token_ids": tok_caps,
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coco-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dataset" / "coco2017",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "result" / "data",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=int, default=5000)
    parser.add_argument("--min-freq", type=int, default=2)
    args = parser.parse_args()

    ann_dir = args.coco_dir / "annotations"
    tr_files, tr_caps = load_captions(ann_dir / "captions_train2017.json")
    va_files, va_caps = load_captions(ann_dir / "captions_val2017.json")

    all_train_ids = sorted(tr_files.keys())
    rng = random.Random(args.seed)
    shuffled = all_train_ids.copy()
    rng.shuffle(shuffled)

    test_ids = sorted(shuffled[: args.test_size])
    train_ids = sorted(shuffled[args.test_size :])
    val_ids = sorted(va_files.keys())

    # 严格核对无重叠
    assert len(set(train_ids) & set(test_ids)) == 0, "Train/Test overlap!"
    assert len(set(val_ids) & set(test_ids)) == 0, "Val/Test overlap!"
    assert len(set(train_ids) & set(val_ids)) == 0, "Train/Val overlap!"

    vocab = build_vocab(train_ids, tr_caps, min_freq=args.min_freq)
    stoi = vocab["stoi"]

    train_records = encode_split(train_ids, tr_files, tr_caps, stoi, "train2017")
    val_records = encode_split(val_ids, va_files, va_caps, stoi, "val2017")
    test_records = encode_split(test_ids, tr_files, tr_caps, stoi, "train2017")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "train_samples.json").write_text(json.dumps(train_records, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "val_samples.json").write_text(json.dumps(val_records, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "test_samples.json").write_text(json.dumps(test_records, ensure_ascii=False), encoding="utf-8")

    split_ids = {"seed": args.seed, "train": train_ids, "val": val_ids, "test": test_ids}
    (args.out_dir / "split_ids.json").write_text(json.dumps(split_ids), encoding="utf-8")

    summary = {
        "seed": args.seed,
        "min_freq": args.min_freq,
        "vocab_size": len(vocab["itos"]),
        "total_raw_tokens_in_train": vocab["total_raw_tokens"],
        "train_images": len(train_records),
        "train_captions": sum(len(r["token_ids"]) for r in train_records),
        "val_images": len(val_records),
        "val_captions": sum(len(r["token_ids"]) for r in val_records),
        "test_images": len(test_records),
        "test_captions": sum(len(r["token_ids"]) for r in test_records),
    }
    (args.out_dir / "splits_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
