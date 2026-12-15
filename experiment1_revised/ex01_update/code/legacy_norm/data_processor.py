
import argparse
from collections import Counter
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory

from PIL import Image


CHARS = list("一二三十口日目田中山木本人入大天太土士王")
DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
TRAIN_DIR = DATASET_DIR / "CASIA-HWDB1.1" / "train"
OUTPUT_DIR = DATASET_DIR / "processed_dataset"

# GNT 记录头依次为长度、两个 GB 编码字节、宽度和高度。
GNT_HEADER = Struct("<I2sHH")
CHAR_BY_TAG = {char.encode("gb2312"): char for char in CHARS}


def selected_samples(path):
  
    file_size = path.stat().st_size
    with path.open("rb") as source:
        offset = 0
        index = 0
        while offset < file_size:
            index += 1
            header = source.read(GNT_HEADER.size)
            if len(header) != GNT_HEADER.size:
                raise ValueError(f"{path.name} 第 {index} 条记录的 GNT 头不完整")

            record_size, tag, width, height = GNT_HEADER.unpack(header)
            pixel_count = width * height
            if (
                not pixel_count
                or record_size != GNT_HEADER.size + pixel_count
                or offset + record_size > file_size
            ):
                raise ValueError(f"{path.name} 第 {index} 条记录的尺寸或长度无效")

            offset += record_size
            char = CHAR_BY_TAG.get(tag)
            if char is None:
                source.seek(offset)
                continue

            pixels = source.read(pixel_count)
            if len(pixels) != pixel_count:
                raise ValueError(f"{path.name} 第 {index} 条记录的位图不完整")
            yield index, char, (width, height), pixels


def process_dataset(source_dir, output_dir):
    gnt_files = sorted(source_dir.glob("*.gnt"))
    if not gnt_files:
        raise ValueError(f"未找到训练 GNT 文件：{source_dir}")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"输出路径必须是空目录或尚未创建：{output_dir}")

    counts = Counter()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gnt-filter-", dir=output_dir.parent) as temp_dir:
        staging = Path(temp_dir) / "images"
        staging.mkdir()
        for char in CHARS:
            (staging / char).mkdir()

        for path in gnt_files:
            for index, char, size, pixels in selected_samples(path):
                filename = f"{path.stem}_{index:04d}.png"
                with Image.frombytes("L", size, pixels) as image:
                    image.save(staging / char / filename)
                counts[char] += 1

        missing = [char for char in CHARS if counts[char] == 0]
        if missing:
            raise ValueError(f"训练数据中未找到以下字类：{'、'.join(missing)}")
        if output_dir.exists():
            output_dir.rmdir()
        staging.rename(output_dir)

    return len(gnt_files), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=TRAIN_DIR, help="训练 GNT 文件目录")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="输出目录")
    args = parser.parse_args()
    try:
        file_count, counts = process_dataset(args.source, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"数据处理失败：{error}\n")

    print(f"扫描 {file_count} 个 GNT 文件，保存 {sum(counts.values())} 张图片。")
    print("  ".join(f"{char} {counts[char]}" for char in CHARS))
    print(f"输出目录：{args.output.resolve()}")


if __name__ == "__main__":
    main()
