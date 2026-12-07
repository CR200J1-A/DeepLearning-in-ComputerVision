"""训练深度可分离 CNN，评估 CASIA 与自写单字裁剪数据。"""

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

import train_cnn


class DepthwiseSeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class DepthwiseSeparableCNN(train_cnn.BasicCNN):
    @staticmethod
    def conv_block(in_channels, out_channels):
        return nn.Sequential(
            DepthwiseSeparableConv(in_channels, out_channels),
            DepthwiseSeparableConv(out_channels, out_channels),
            nn.MaxPool2d(2, 2),
        )


def evaluate_splits(checkpoint, public_root, handwritten_root, result, device, public_test=None,
                    *, model_factory=DepthwiseSeparableCNN):
    if public_test is None:
        public_test = train_cnn.evaluate(checkpoint, public_root, result, device, model_factory=model_factory)

    all_metrics = {"casia_test": public_test}
    for name, root, split in (
        ("casia_val", public_root, "val"),
        ("handwritten_val", handwritten_root, "val"),
        ("handwritten_test", handwritten_root, "test"),
    ):
        print(f"Evaluating {name}", flush=True)
        all_metrics[name] = train_cnn.evaluate(
            checkpoint, root, result / "evaluations" / name, device,
            model_factory=model_factory, split=split, benchmark=False,
        )

    fields = ("samples", "correct", "top1_accuracy", "macro_f1", "loss")
    train_cnn.write_csv(
        result / "metrics" / "split_comparison.csv", ("split", *fields),
        ((name, *(metrics[field] for field in fields)) for name, metrics in all_metrics.items()),
    )


def main(*, model_factory=DepthwiseSeparableCNN, run_prefix="DSCNN", description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--mode", choices=("train", "evaluate", "inference", "summary"), default="train")
    parser.add_argument("--dataset", type=Path, default=train_cnn.SPLIT_DIR)
    parser.add_argument("--handwritten", type=Path, default=train_cnn.EXPERIMENT_DIR / "dataset" / "handwritten")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--smoke", action="store_true", help="只用少量公开训练和验证样本运行一轮")
    args = parser.parse_args()
    if args.mode in ("evaluate", "inference") and args.checkpoint is None:
        parser.error("评估和推理需要 --checkpoint")
    if args.mode == "inference" and args.image is None:
        parser.error("推理需要 --image")

    config = train_cnn.ExperimentConfig()
    if args.smoke:
        config = replace(config, epochs=1, smoke=True, train_samples_per_class=8, val_samples_per_class=4)
    train_cnn.seed_everything(config.seed)
    if args.mode == "summary":
        _, summary = train_cnn.model_summary(model_factory(config.expected_classes, config.dropout), config)
        print(summary)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "inference":
        train_cnn.predict_one(args.image, args.checkpoint, device, model_factory=model_factory)
        return

    stamp = datetime.now(train_cnn.SHANGHAI_TIME).strftime("%Y%m%d_%H%M%S_%f")
    suffix = {"evaluate": "_reevaluation"}.get(args.mode, "_smoke" if args.smoke else "")
    run_name = f"{run_prefix}_{stamp}{suffix}"
    result = train_cnn.RESULT_DIR / run_name
    checkpoint = args.checkpoint
    public_test = None
    if args.mode == "train":
        checkpoint = train_cnn.MODEL_DIR / run_name / f"best_model_{stamp}.pth"
        public_test = train_cnn.train(args.dataset.resolve(), result, checkpoint, config, device,
                                      model_factory=model_factory)
    evaluate_splits(checkpoint, args.dataset, args.handwritten, result, device, public_test,
                    model_factory=model_factory)
    print(f"Split comparison: {result / 'metrics' / 'split_comparison.csv'}")


if __name__ == "__main__":
    main()
