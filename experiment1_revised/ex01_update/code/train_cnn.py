
import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import platform
import random
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, ft2font, pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from data_processor import CHARS, DATASET_DIR, OUTPUT_DIR, TRAIN_DIR, process_dataset


EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = EXPERIMENT_DIR / "result"
MODEL_DIR = EXPERIMENT_DIR / "models"
SPLIT_DIR = RESULT_DIR / "dataset"
TEST_GNT_DIR = DATASET_DIR / "CASIA-HWDB1.1" / "test"
RUN_PREFIX = "CNN_BASIC_"
SHANGHAI_TIME = timezone(timedelta(hours=8))
CHECKPOINT_INTERVAL = 10


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "CASIA-HWDB1.1"
    expected_classes: int = 20
    image_size: int = 64
    batch_size: int = 128
    epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    min_lr: float = 0.00001
    dropout: float = 0.2
    seed: int = 42
    validation_ratio: float = 0.15
    workers: int = 0
    augment: bool = True
    rotation_degrees: float = 8.0
    translation_fraction: float = 0.05
    scale_min: float = 0.95
    scale_max: float = 1.05
    smoke: bool = False
    train_samples_per_class: int | None = None
    val_samples_per_class: int | None = None


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, images):
        return self.layers(images)


class BasicCNN(nn.Module):
    conv_block = ConvBlock

    def __init__(self, num_classes=20, dropout=0.2):
        super().__init__()
        self.features = nn.Sequential(
            self.conv_block(1, 32),
            self.conv_block(32, 64),
            self.conv_block(64, 128),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, images):
        features = self.features(images)
        return self.classifier(features)


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def gnt_writers(directory):
    writers = {path.stem for path in directory.glob("*.gnt")}
    if not writers:
        raise ValueError(f"未找到官方 GNT 文件：{directory}")
    return writers


def prepare_dataset(output, config):
    """按书写者拆分官方训练集，单独从官方测试 GNT 导出测试集。"""
    if output.exists():
        raise FileExistsError(f"数据目录已存在：{output}")
    official_train = gnt_writers(TRAIN_DIR)
    official_test = gnt_writers(TEST_GNT_DIR)
    if official_train & official_test:
        raise ValueError("官方训练集和测试集包含重复书写者")

    writers = sorted(official_train)
    val_count = round(len(writers) * config.validation_ratio)
    if not 0 < val_count < len(writers):
        raise ValueError("官方训练集的书写者数量不足以划分训练集和验证集")
    validation = set(random.Random(config.seed).sample(writers, val_count))
    training = official_train - validation
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".basic-cnn-data-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        staged = temporary / "splits"
        source = OUTPUT_DIR
        if not source.is_dir():
            source = temporary / "processed_train"
            process_dataset(TRAIN_DIR, source)

        seen_writers = set()
        counts = {split: Counter() for split in ("train", "val", "test")}
        for char in CHARS:
            for split in ("train", "val"):
                (staged / split / char).mkdir(parents=True)
            for image in sorted((source / char).glob("*.png")):
                writer, _, index = image.stem.rpartition("_")
                if writer not in official_train or not index.isdecimal():
                    raise ValueError(f"无法从筛选结果确认官方训练书写者：{image}")
                seen_writers.add(writer)
                split = "val" if writer in validation else "train"
                shutil.copyfile(image, staged / split / char / image.name)
                counts[split][char] += 1
        if seen_writers != official_train:
            raise ValueError(f"筛选结果缺少官方训练书写者：{sorted(official_train - seen_writers)}")
        for split in ("train", "val"):
            missing = [char for char in CHARS if counts[split][char] == 0]
            if missing:
                raise ValueError(f"{split} 缺少类别：{', '.join(missing)}")

        _, counts["test"] = process_dataset(TEST_GNT_DIR, staged / "test")
        write_json(staged / "splits.json", {
            "dataset": config.dataset,
            "seed": config.seed,
            "validation_ratio": config.validation_ratio,
            "writers": {"train": sorted(training), "val": sorted(validation), "test": sorted(official_test)},
            "class_counts": counts,
        })
        staged.rename(output)
    for split, per_class in counts.items():
        print(f"{split}: {sum(per_class.values())} samples")
    print(f"ImageFolder datasets: {output}")


def load_grayscale(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("L")


def has_dark_border(image):
    """由四条边的像素判断背景方向。CASIA 的标准图像为白底黑字。"""
    w, h = image.size
    edges = ((0, 0, w, 1), (0, h - 1, w, h), (0, 0, 1, h), (w - 1, 0, w, h))
    dark_pixels = sum(sum(image.crop(edge).histogram()[:128]) for edge in edges)
    return dark_pixels > w + h


class Letterbox:
    def __init__(self, size):
        self.size = size

    def __call__(self, image):
        if has_dark_border(image):
            image = ImageOps.invert(image)
        w, h = image.size
        scale = self.size / max(w, h)
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        resized = image.resize(new_size, Image.Resampling.BILINEAR)
        canvas = Image.new("L", (self.size, self.size), color=255)
        canvas.paste(resized, tuple((self.size - edge) // 2 for edge in new_size))
        return canvas


def image_transform(config, training=False):
    steps = [Letterbox(config.image_size)]
    if training and config.augment:
        steps.append(transforms.RandomAffine(
            degrees=config.rotation_degrees,
            translate=(config.translation_fraction, config.translation_fraction),
            scale=(config.scale_min, config.scale_max),
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=255,
        ))
    steps.extend((transforms.ToTensor(), transforms.Normalize(mean=(0.5,), std=(0.5,))))
    return transforms.Compose(steps)


def load_split(root, split, config, expected_mapping=None):
    path = root / split
    if not path.is_dir():
        raise FileNotFoundError(f"缺少 {split} 数据目录：{path}")
    try:
        dataset = datasets.ImageFolder(path, transform=image_transform(config, split == "train"), loader=load_grayscale)
    except FileNotFoundError as error:
        raise ValueError(f"{path} 没有有效图像或包含空类别：{error}") from error
    if expected_mapping is not None and dataset.class_to_idx != expected_mapping:
        raise ValueError(f"{split} 类别映射不一致：{dataset.class_to_idx}，预期 {expected_mapping}")
    if len(dataset.classes) != config.expected_classes:
        raise ValueError(f"{split} 类别数为 {len(dataset.classes)}，预期 {config.expected_classes}")

    dark_count = 0
    for filename, _ in dataset.samples:
        try:
            with Image.open(filename) as image:
                image.verify()
            dark_count += has_dark_border(load_grayscale(filename))
        except (OSError, ValueError, SyntaxError) as error:
            raise ValueError(f"{split} 包含损坏图像：{filename}") from error
    print(f"{split}: {len(dataset)} verified images, {dark_count} with dark borders")
    return dataset, {"samples": len(dataset), "dark_border_images": dark_count}


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(dataset, config, device, split):
    limit = {"train": config.train_samples_per_class, "val": config.val_samples_per_class}.get(split)
    if limit is not None:
        indices = []
        counts = Counter()
        shuffled = list(range(len(dataset)))
        random.Random(config.seed).shuffle(shuffled)
        for index in shuffled:
            target = dataset.targets[index]
            if counts[target] < limit:
                indices.append(index)
                counts[target] += 1
        dataset = Subset(dataset, indices)
    return DataLoader(
        dataset, batch_size=config.batch_size, shuffle=split == "train", num_workers=config.workers,
        pin_memory=device.type == "cuda", persistent_workers=config.workers > 0,
        worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(config.seed),
    )


def verify_disjoint(first, second):
    first_files = {Path(path).resolve() for path, _ in first.samples}
    second_files = {Path(path).resolve() for path, _ in second.samples}
    if first_files & second_files:
        raise ValueError(f"不同划分引用了同一个图像文件：{first_files & second_files}")


def model_summary(model, config):
    lines = []
    handles = []

    def capture(name):
        def hook(_module, _inputs, output):
            lines.append(f"{name:26} {tuple(output.shape)}")
        return hook

    for name, module in model.named_modules():
        if isinstance(module, ConvBlock) or not list(module.children()):
            handles.append(module.register_forward_hook(capture(name)))

    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            images = torch.rand(2, 1, config.image_size, config.image_size)
            output = model(images)
    finally:
        for handle in handles:
            handle.remove()
        model.train(training)

    parameters = sum(parameter.numel() for parameter in model.parameters())
    classifier = model.classifier[-1]
    assert output.shape == (2, classifier.out_features)
    description = "\n".join((str(model), "", f"Input: {tuple(images.shape)}", *lines,
                             f"Output: {tuple(output.shape)}", f"Parameters: {parameters:,}"))
    return parameters, description


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_epoch(model, loader, criterion, device, optimizer=None, collect_predictions=False):
    training = optimizer is not None
    model.train(training)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    correct = torch.zeros((), device=device, dtype=torch.long)
    samples = 0
    true_labels, predictions = [], []
    gradient_context = torch.enable_grad if training else torch.no_grad

    with gradient_context():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            predicted = logits.detach().argmax(dim=1)
            loss_sum += loss.detach() * batch_size
            correct += (predicted == targets).sum()
            samples += batch_size
            if collect_predictions:
                true_labels.extend(targets.tolist())
                predictions.extend(predicted.tolist())

    correct_count = correct.item()
    return {
        "loss": loss_sum.item() / samples, "accuracy": correct_count / samples,
        "correct": correct_count, "samples": samples, "targets": true_labels, "predictions": predictions,
    }


PLOT_STYLE = {
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "lines.linewidth": 1.8, "font.size": 10,
}


def save_figure(figure, path):
    figure.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(figure)


def plot_history(history, figures):
    epochs = [row["epoch"] for row in history]
    with plt.rc_context(PLOT_STYLE):
        for metric, title in (("loss", "Cross-entropy loss"), ("accuracy", "Accuracy"), ("error", "Error rate")):
            figure, axes = plt.subplots(figsize=(6.8, 4))
            for split, name in (("train", "Train"), ("val", "Validation")):
                axes.plot(epochs, [row[f"{split}_{metric}"] for row in history], label=name, marker="o" if len(epochs) == 1 else None)
            axes.set(title=title, xlabel="Epoch", ylabel=title)
            axes.legend()
            axes.xaxis.get_major_locator().set_params(integer=True)
            save_figure(figure, figures / f"{metric}.png")

        figure, axes = plt.subplots(figsize=(6.8, 4))
        axes.plot(epochs, [row["learning_rate"] for row in history], marker="o" if len(epochs) == 1 else None)
        axes.set(title="Learning rate schedule", xlabel="Epoch", ylabel="Learning rate")
        axes.xaxis.get_major_locator().set_params(integer=True)
        save_figure(figure, figures / "learning_rate.png")


def chinese_tick_font(classes):
    code_points = {ord(char) for label in classes for char in label}
    for family in ("SimHei", "Microsoft YaHei", "SimSun", "Noto Sans CJK SC", "PingFang SC", "WenQuanYi Zen Hei"):
        try:
            path = font_manager.findfont(font_manager.FontProperties(family=[family]), fallback_to_default=False)
            if code_points.issubset(ft2font.FT2Font(path).get_charmap()):
                return font_manager.FontProperties(fname=path, size=9)
        except (ValueError, OSError, RuntimeError):
            continue
    raise ValueError("找不到覆盖所有类别的中文字体。请安装思源黑体或 Noto Sans CJK SC 后重新评估。")


def plot_test_results(classes, matrix, accuracies, figures, tick_font, split="test"):
    positions = np.arange(len(classes))
    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(figsize=(8, 4.2))
        axes.bar(positions, accuracies, color="#317287", zorder=2)
        axes.set(title="Per-class accuracy", xlabel="True class", ylabel="Accuracy", ylim=(0, 1.05))
        axes.set_xticks(positions, classes, fontproperties=tick_font)
        axes.grid(axis="x", visible=False)
        save_figure(figure, figures / "per_class_accuracy.png")

        figure, axes = plt.subplots(figsize=(8, 7))
        axes.grid(False)
        heatmap = axes.imshow(matrix, cmap="Blues", interpolation="nearest")
        axes.set(title=f"{split.title()} confusion matrix", xlabel="Predicted class", ylabel="True class")
        axes.set_xticks(positions, classes, fontproperties=tick_font)
        axes.set_yticks(positions, classes, fontproperties=tick_font)
        figure.colorbar(heatmap, ax=axes, label="Samples", shrink=0.8)
        save_figure(figure, figures / "confusion_matrix.png")


def device_info(device):
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else (platform.processor() or platform.machine())
    return {"type": device.type, "name": name, "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda, "cpu_threads": torch.get_num_threads()}


def benchmark_inference(model, device, config):
    model.eval()
    sample = torch.zeros((1, 1, config.image_size, config.image_size), device=device)
    warmup, repeats = 30, 200
    timings = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        synchronize(device)
        for _ in range(repeats):
            start = perf_counter()
            model(sample)
            synchronize(device)
            timings.append((perf_counter() - start) * 1000)
    return {"batch_size": 1, "warmup_iterations": warmup, "timed_iterations": repeats,
            "mean_ms": float(np.mean(timings)), "median_ms": float(np.median(timings)),
            "input_shape": list(sample.shape), "dtype": str(sample.dtype), "input": "resident synthetic tensor",
            "scope": "model forward only, synchronized on CUDA"}


def load_checkpoint(path, device, *, model_factory=None):
    if not path.is_file():
        raise FileNotFoundError(f"找不到权重：{path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = ExperimentConfig(**checkpoint["config"])
    mapping = checkpoint["class_to_idx"]
    model = (model_factory or BasicCNN)(len(mapping), config.dropout)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device), config, checkpoint


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def evaluate(checkpoint_path, dataset_root, result, device, reference_splits=(), timing=None,
             *, model_factory=None, split="test", benchmark=True):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    model, config, checkpoint = load_checkpoint(checkpoint_path, device, model_factory=model_factory)
    mapping = checkpoint["class_to_idx"]
    classes = sorted(mapping, key=mapping.get)
    test_set, audit = load_split(dataset_root, split, config, mapping)
    for reference in reference_splits:
        verify_disjoint(reference, test_set)
    # Use the evaluation loader without the smoke-training validation limit.
    test_loader = make_loader(test_set, config, device, "test")
    test = run_epoch(model, test_loader, nn.CrossEntropyLoss(), device, collect_predictions=True)

    labels = list(range(len(classes)))
    y_true, y_pred = test["targets"], test["predictions"]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0,
    )
    support = matrix.sum(axis=1)
    accuracies = matrix.diagonal() / support
    pairs = []
    for first in labels:
        for second in range(first + 1, len(classes)):
            forward, reverse = int(matrix[first, second]), int(matrix[second, first])
            if forward + reverse:
                pairs.append((classes[first], classes[second], forward, reverse, forward + reverse))
    pairs.sort(key=lambda row: (-row[-1], row[0], row[1]))

    metrics = {
        "run_type": "smoke" if config.smoke else "full", "checkpoint": str(checkpoint_path.resolve()),
        "best_epoch": checkpoint.get("best_epoch"),
        "checkpoint_epoch": checkpoint.get("epoch", checkpoint.get("best_epoch")),
        "validation_accuracy": checkpoint["validation_accuracy"],
        "validation_loss": checkpoint["validation_loss"], f"{split}_data": str((dataset_root / split).resolve()),
        f"{split}_data_audit": audit, "samples": test["samples"], "correct": test["correct"],
        "loss": test["loss"], "top1_accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision), "macro_recall": float(recall), "macro_f1": float(f1),
        "parameters": sum(p.numel() for p in model.parameters()), "device": device_info(device),
        "training_timing": timing,
    }
    if benchmark:
        metrics["single_character_inference"] = benchmark_inference(model, device, config)

    metrics_dir, figures = result / "metrics", result / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    write_json(metrics_dir / f"{split}_metrics.json", metrics)
    write_csv(metrics_dir / "per_class_accuracy.csv", ("character", "samples", "correct", "accuracy"),
              zip(classes, support, matrix.diagonal(), accuracies))
    write_csv(metrics_dir / "confusion_matrix.csv", ("true\\predicted", *classes),
              ((char, *row) for char, row in zip(classes, matrix)))
    write_csv(metrics_dir / "error_pairs.csv", ("char_a", "char_b", "a_predicted_as_b", "b_predicted_as_a", "total"), pairs)
    plot_test_results(classes, matrix, accuracies, figures, chinese_tick_font(classes), split)

    print(f"{split.title()} Top-1: {metrics['top1_accuracy']:.2%}, macro F1: {f1:.4f}, device: {metrics['device']['name']}")
    if benchmark:
        print(f"Batch-1 forward: {metrics['single_character_inference']['mean_ms']:.3f} ms (mean of 200)")
    for first, second, forward, reverse, _ in pairs[:5]:
        print(f"  {first} -> {second}: {forward}; {second} -> {first}: {reverse}")
    return metrics


def train(dataset_root, result, best_path, config, device, *, model_factory=None):
    weights_dir = best_path.parent
    if result.exists() or weights_dir.exists():
        raise FileExistsError("此运行已有结果或权重，请使用不同的 --run-name")
    if not dataset_root.exists():
        if dataset_root != SPLIT_DIR:
            raise FileNotFoundError(f"数据根目录不存在：{dataset_root}")
        prepare_dataset(dataset_root, config)

    train_set, train_audit = load_split(dataset_root, "train", config)
    val_set, val_audit = load_split(dataset_root, "val", config, train_set.class_to_idx)
    verify_disjoint(train_set, val_set)
    chinese_tick_font(train_set.classes)
    train_loader = make_loader(train_set, config, device, "train")
    val_loader = make_loader(val_set, config, device, "val")

    model = (model_factory or BasicCNN)(len(train_set.classes), config.dropout)
    parameters, summary = model_summary(model, config)
    print(summary)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.min_lr)

    result.mkdir(parents=True)
    weights_dir.mkdir(parents=True)
    figures = result / "figures"
    figures.mkdir(exist_ok=True)
    config_dict = asdict(config)
    write_json(result / "run_config.json", {
        "model": model.__class__.__name__, "config": config_dict, "class_to_idx": train_set.class_to_idx,
        "optimizer": "AdamW", "scheduler": "CosineAnnealingLR", "loss_function": "CrossEntropyLoss",
        "checkpoint_interval": CHECKPOINT_INTERVAL, "best_model": str(best_path.resolve()),
        "input_channels": 1, "activation": "ReLU", "normalize_mean": [0.5], "normalize_std": [0.5],
        "dataset_root": str(dataset_root.resolve()), "device": device_info(device), "parameters": parameters,
        "train": {**train_audit, "used_samples": len(train_loader.dataset)},
        "val": {**val_audit, "used_samples": len(val_loader.dataset)},
    })
    (result / "model_summary.txt").write_text(summary + "\n", encoding="utf-8")

    history = []
    best_score = (float("-inf"), float("-inf"))
    synchronize(device)
    started = perf_counter()
    columns = ("epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy", "train_error",
               "val_error", "learning_rate", "epoch_training_time_seconds")
    with (result / "training_log.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for epoch in range(1, config.epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            synchronize(device)
            epoch_start = perf_counter()
            training = run_epoch(model, train_loader, criterion, device, optimizer)
            synchronize(device)
            epoch_time = perf_counter() - epoch_start
            validation = run_epoch(model, val_loader, criterion, device)
            scheduler.step()

            row = {
                "epoch": epoch, "train_loss": training["loss"], "val_loss": validation["loss"],
                "train_accuracy": training["accuracy"], "val_accuracy": validation["accuracy"],
                "train_error": 1 - training["accuracy"], "val_error": 1 - validation["accuracy"],
                "learning_rate": lr, "epoch_training_time_seconds": epoch_time,
            }
            history.append(row)
            writer.writerow(row)
            stream.flush()
            score = (validation["correct"], -validation["loss"])
            improved = score > best_score
            periodic = epoch % CHECKPOINT_INTERVAL == 0
            if improved or periodic:
                saved_at = datetime.now(SHANGHAI_TIME)
                payload = {
                    "model_state_dict": model.state_dict(), "config": config_dict,
                    "class_to_idx": train_set.class_to_idx, "epoch": epoch,
                    "saved_at": saved_at.isoformat(timespec="seconds"),
                    "validation_accuracy": validation["accuracy"], "validation_loss": validation["loss"],
                }
                if improved:
                    save_checkpoint(best_path, {**payload, "best_epoch": epoch})
                    best_score = score
                if periodic:
                    stamp = saved_at.strftime("%Y%m%d_%H%M%S")
                    path = weights_dir / f"checkpoint_epoch_{epoch:03d}_{stamp}.pth"
                    save_checkpoint(path, {
                        **payload, "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                    })
                    print(f"Checkpoint: {path}", flush=True)
            print(f"Epoch {epoch:02d}/{config.epochs}  loss {training['loss']:.4f}/{validation['loss']:.4f}  "
                  f"acc {training['accuracy']:.2%}/{validation['accuracy']:.2%}  lr {lr:.6f}  train {epoch_time:.2f}s",
                  flush=True)

    timing = {"train_epochs_seconds": sum(row["epoch_training_time_seconds"] for row in history),
              "training_and_validation_wall_seconds": perf_counter() - started}
    write_json(result / "training_timing.json", timing)
    plot_history(history, figures)
    metrics = evaluate(best_path, dataset_root, result, device, (train_set, val_set), timing,
                       model_factory=model_factory)
    print(f"Results: {result}\nBest weights: {best_path}")
    return metrics


def predict_one(path, checkpoint_path, device, *, model_factory=None):
    model, config, checkpoint = load_checkpoint(checkpoint_path, device, model_factory=model_factory)
    classes = sorted(checkpoint["class_to_idx"], key=checkpoint["class_to_idx"].get)
    inputs = image_transform(config)(load_grayscale(path)).unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        scores, indices = model(inputs).softmax(dim=1)[0].topk(min(3, len(classes)))
    print(json.dumps([{"character": classes[i], "probability": value}
                      for i, value in zip(indices.tolist(), scores.tolist())], ensure_ascii=False, indent=2))


def default_feature_map_images(dataset_root, target_chars=("一", "中", "本", "土")):
    test_dir = dataset_root / "test"
    selected = []
    for char in target_chars:
        char_dir = test_dir / char
        if char_dir.is_dir():
            files = sorted(char_dir.glob("*.png"))
            if files:
                selected.append((char, files[0]))
    if not selected:
        raise ValueError(f"未在测试集中找到可用于可视化特征图的样本：{test_dir}")
    return selected


def export_feature_maps(image_paths, checkpoint_path, dataset_root, output_dir, device, top_k=8):
    model, config, checkpoint = load_checkpoint(checkpoint_path, device)
    classes = sorted(checkpoint["class_to_idx"], key=checkpoint["class_to_idx"].get)
    transform = image_transform(config)
    font = chinese_tick_font(classes)
    output_dir.mkdir(parents=True, exist_ok=True)

    if image_paths:
        samples = [(p.parent.name if p.parent.name in classes else p.stem, p) for p in image_paths]
    else:
        samples = default_feature_map_images(dataset_root)

    model.eval()
    saved_paths = []
    overview_rows = []
    block_titles = ["ConvBlock 0 (32×32)", "ConvBlock 1 (16×16)", "ConvBlock 2 (8×8)"]

    for idx, (label, path) in enumerate(samples, 1):
        raw = load_grayscale(path)
        inputs = transform(raw).unsqueeze(0).to(device)
        fmaps = []
        with torch.inference_mode():
            x = inputs
            for block in model.features:
                x = block(x)
                fmaps.append(x[0].detach().cpu())
            probs = model.classifier(x).softmax(dim=1)[0]
            pred_idx = int(probs.argmax().item())
            pred_char = classes[pred_idx]
            pred_prob = float(probs[pred_idx].item())

        input_vis = inputs[0, 0].detach().cpu().numpy() * 0.5 + 0.5
        overview_rows.append((label, pred_char, pred_prob, input_vis, fmaps))

        fig, axes = plt.subplots(len(fmaps), top_k + 1, figsize=(1.45 * (top_k + 1), 1.65 * len(fmaps)))
        for row_idx, fmap in enumerate(fmaps):
            ax0 = axes[row_idx, 0]
            if row_idx == 0:
                ax0.imshow(input_vis, cmap="gray", vmin=0, vmax=1)
                ax0.set_title(f"输入: {label}\n预测: {pred_char} ({pred_prob:.1%})", fontproperties=font, fontsize=9)
            else:
                ax0.axis("off")
            ax0.set_ylabel(block_titles[row_idx], fontsize=8)
            ax0.set_xticks([])
            ax0.set_yticks([])

            channel_scores = fmap.abs().mean(dim=(1, 2))
            top_channels = torch.topk(channel_scores, k=min(top_k, fmap.shape[0])).indices.tolist()
            for col_idx in range(top_k):
                ax = axes[row_idx, col_idx + 1]
                if col_idx < len(top_channels):
                    ch = top_channels[col_idx]
                    ax.imshow(fmap[ch].numpy(), cmap="viridis")
                    ax.set_title(f"Ch {ch}", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])

        fig.suptitle(f"BasicCNN 特征图示例 — 样本 {label} ({path.name})", fontproperties=font, fontsize=11)
        fig.tight_layout()
        out_file = output_dir / f"feature_map_{idx:02d}_{label}.png"
        save_figure(fig, out_file)
        saved_paths.append(out_file)

    # 额外输出一张多样本总览图（每个样本展示输入 + 每个 ConvBlock 响应最强的 2 个通道）。
    fig, axes = plt.subplots(len(overview_rows), 7, figsize=(10.5, 1.85 * len(overview_rows)))
    if len(overview_rows) == 1:
        axes = np.expand_dims(axes, axis=0)
    col_headers = ["输入 (64×64)", "Block0 Top1", "Block0 Top2", "Block1 Top1", "Block1 Top2", "Block2 Top1", "Block2 Top2"]
    for row_idx, (label, pred_char, pred_prob, input_vis, fmaps) in enumerate(overview_rows):
        ax0 = axes[row_idx, 0]
        ax0.imshow(input_vis, cmap="gray", vmin=0, vmax=1)
        ax0.set_ylabel(f"{label} → {pred_char}\n({pred_prob:.1%})", fontproperties=font, fontsize=9)
        ax0.set_xticks([])
        ax0.set_yticks([])
        if row_idx == 0:
            ax0.set_title(col_headers[0], fontproperties=font, fontsize=9)
        col_cursor = 1
        for fmap in fmaps:
            top2 = torch.topk(fmap.abs().mean(dim=(1, 2)), k=min(2, fmap.shape[0])).indices.tolist()
            for ch in top2:
                ax = axes[row_idx, col_cursor]
                ax.imshow(fmap[ch].numpy(), cmap="viridis")
                if row_idx == 0:
                    ax.set_title(col_headers[col_cursor], fontproperties=font, fontsize=9)
                ax.set_xlabel(f"ch {ch}", fontsize=7)
                ax.set_xticks([])
                ax.set_yticks([])
                col_cursor += 1
    fig.tight_layout()
    overview_file = output_dir / "feature_maps_overview.png"
    save_figure(fig, overview_file)
    saved_paths.append(overview_file)

    print(f"Exported {len(saved_paths)} feature map figures to: {output_dir}")
    for p in saved_paths:
        print(f"  - {p}")


def new_run_name(label=None):
    stamp = datetime.now(SHANGHAI_TIME).strftime("%Y%m%d_%H%M%S")
    suffix = f"_{label}" if label else ""
    return f"{RUN_PREFIX}{stamp}{suffix}"


def best_run_model(run_name):
    stamp = run_name.removeprefix(RUN_PREFIX)
    return MODEL_DIR / run_name / f"best_model_{stamp}.pth"


def find_saved_run(name, smoke):
    if name and (RESULT_DIR / name).is_dir():
        return RESULT_DIR / name

    for result in sorted(RESULT_DIR.glob(f"{RUN_PREFIX}*"), reverse=True):
        metrics_path = result / "metrics" / "test_metrics.json"
        if not metrics_path.is_file():
            continue
        if name and name != "smoke":
            if result.name.endswith(f"_{name}"):
                return result
        else:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            expected = "smoke" if smoke or name == "smoke" else "full"
            if metrics["run_type"] == expected:
                return result
    return None


def find_run_checkpoint(result):
    checkpoint = best_run_model(result.name)
    legacy = checkpoint.with_name("best_model.pth")
    for path in (checkpoint, legacy):
        if path.is_file():
            return path

    metrics_path = result / "metrics" / "test_metrics.json"
    if metrics_path.is_file():
        # 迁移后的历史结果沿用指标文件记录的权重位置。
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        return Path(metrics["checkpoint"])
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "summary", "train", "evaluate", "inference", "feature_maps"), default="train")
    parser.add_argument("--dataset", type=Path, default=SPLIT_DIR, help="包含 train、val、test 的 ImageFolder 根目录")
    parser.add_argument("--run-name", help="训练时附加在时间戳后，评估或推理时指定已有运行名称")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader 工作进程数")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="仅训练一轮，每个训练/验证类分别最多 8/4 张")
    parser.add_argument("--checkpoint", type=Path, help="评估、推理或特征图可视化使用的权重路径")
    parser.add_argument("--image", type=Path, help="推理模式下的单字图片")
    parser.add_argument("--images", type=Path, nargs="+", help="feature_maps 模式下的单字图片路径列表（默认自动从测试集选取）")
    parser.add_argument("--output-dir", type=Path, help="feature_maps 模式输出目录（默认保存到对应运行结果的 figures/feature_maps）")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers 不能为负数")
    if args.run_name and not all(char.isascii() and (char.isalnum() or char in "-_") for char in args.run_name):
        parser.error("--run-name 仅接受英文字母、数字、连字符和下划线")
    if args.mode == "inference" and args.image is None:
        parser.error("推理需要 --image")
    if args.checkpoint is not None and args.mode not in ("evaluate", "inference", "feature_maps"):
        parser.error("--checkpoint 适用于 evaluate、inference 和 feature_maps")

    config = ExperimentConfig(workers=args.workers, augment=not args.no_augmentation)
    if args.smoke:
        config = replace(config, epochs=1, smoke=True, train_samples_per_class=8, val_samples_per_class=4)
    dataset = args.dataset.resolve()
    try:
        if args.mode == "prepare":
            prepare_dataset(dataset, config)
            return
        seed_everything(config.seed)
        if args.mode == "summary":
            _, summary = model_summary(BasicCNN(config.expected_classes, config.dropout), config)
            print(summary)
            return
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.mode == "train":
            run_name = new_run_name(args.run_name)
            train(dataset, RESULT_DIR / run_name, best_run_model(run_name), config, device)
            return

        result = find_saved_run(args.run_name, args.smoke)
        if result is None and args.checkpoint is None:
            label = args.run_name or ("smoke" if args.smoke else "")
            checkpoint = MODEL_DIR / label / "best_model.pth"
        else:
            checkpoint = args.checkpoint or find_run_checkpoint(result)
        if args.mode == "evaluate":
            result = result or (RESULT_DIR / new_run_name(args.run_name))
            evaluate(checkpoint, dataset, result / "reevaluation", device)
        elif args.mode == "feature_maps":
            out_dir = args.output_dir or ((result / "figures" / "feature_maps") if result else (RESULT_DIR / "feature_maps"))
            export_feature_maps(args.images, checkpoint, dataset, out_dir, device)
        else:
            predict_one(args.image, checkpoint, device)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()


