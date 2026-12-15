# ResNet50 图像特征提取

本目录仅实现图像编码和缓存，不包含语言解码器。依赖 Python、PyTorch、torchvision、Pillow、tqdm；配置文件使用 JSON 格式（也是 YAML 的子集），无需额外 YAML 依赖。使用已安装 PyTorch 的环境，Windows 和 Ubuntu 均可运行。

## 数据与划分

编辑 `configs/feature_extraction.yaml`，其中路径相对于该配置文件所在目录。每个 split 指定 `images` 和 COCO Caption `annotations`。仅提取有参考 caption 的图片，按 image_id 去重。默认训练集和测试集使用 train2017 标注及图片：对排好序的 ID 用 Python `random.Random(42).sample` 留出 5000 张测试图；val 使用全部 val2017。划分算法与随机种子固定，但不保证与旧实验的划分文件相同。若已有划分，在配置中设置 `split_ids` 指向 JSON，包含 `train_image_ids`、`val_image_ids`、`test_image_ids`；此时以该文件为准，并自行确保三者互不重叠。外部测试集可配置独立图片目录、公开 caption 标注，设置 `selection` 为 `all`，并清空 `split_ids`。

## 执行

在 `experiment2/code` 中：

```bash
python extract_features.py --split train --batch_size 32 --num_workers 4
python extract_features.py --split val --batch_size 32
python extract_features.py --split test --batch_size 32
python verify_features.py --split train
# 或顺序运行全部划分；可追加 extract_features.py 支持的参数
python run_all_features.py
```

支持 `--config`、`--cache-root`、`--batch_size`、`--num_workers`、`--image_size`、`--shard_size`、`--precision fp32|fp16|bf16`、`--weights IMAGENET1K_V1|IMAGENET1K_V2`。CUDA 不可用时使用 CPU/FP32。每片最后一个 batch 可能使分片略大于 shard_size。小样本测试必须使用独立目录：

```bash
python extract_features.py --split val --limit 8 --cache-root /tmp/caption-smoke
python verify_features.py --split val --cache-root /tmp/caption-smoke
```

缓存按 split 分片写入，每片原子落盘，程序重启时检查全部已提交分片并跳过其中的图片；未提交的批次会重新提取。损坏或缺失的图片记入 `errors.json` 并在下一次运行时重试。`metadata.json` 保存模型、权重、预处理、数据集哈希、精度和统计数据；配置不一致或分片损坏时停止并报错。需要重新提取时指定新的缓存目录。`index.json` 为图片到分片、行号的映射；`feature_extraction_report.json` 包含各 split 最近一次运行的统计。不要同时对同一个缓存目录启动多个提取进程。

## 后续模型读取

```python
from feature_dataset import FeatureDataset

features = FeatureDataset('../result/features/resnet50/train')
image_id = 12345  # 从 COCO caption 标注的 image_id 获取
if image_id in features:
    vector = features[image_id]  # float32, shape [2048]
```

每个 caption 样本保留原始 image_id，两种解码器均读取同一缓存。读取接口使用有限大小的分片内存缓存；校验工具会逐片检查形状、数值、重复 ID、索引及统计数量。
