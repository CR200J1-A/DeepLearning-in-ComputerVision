# 迁移微调实验复现

在项目根目录 PowerShell 中执行（本机环境）：

```powershell
$py = 'C:\Users\Jyi-Lenovo\miniconda3\envs\pytorch_learning\python.exe'
& $py experiment1_revised/experiments/transfer_finetuning/scripts/audit.py
& $py experiment1_revised/experiments/transfer_finetuning/scripts/evaluate_baselines.py
& $py experiment1_revised/experiments/transfer_finetuning/scripts/smoke_all.py
& $py experiment1_revised/experiments/transfer_finetuning/scripts/plot_results.py
& $py experiment1_revised/experiments/transfer_finetuning/scripts/write_report.py
```

实际微调需要与现有验证、测试页独立采集的手写训练页面和切字，按 `dataset/handwritten/train/characters/<汉字>/` 保存，并将 `dataset/handwritten/train/provenance.json` 写成 `{"independent_pages_confirmed": true, "source_pages": ["训练页标识"]}`，其中页面标识应为真实来源。提供数据后先重新执行审计，再依次执行例如：

```powershell
& $py experiment1_revised/experiments/transfer_finetuning/scripts/train_transfer.py --model basic --strategy head
& $py experiment1_revised/experiments/transfer_finetuning/scripts/train_transfer.py --model basic --strategy partial
& $py experiment1_revised/experiments/transfer_finetuning/scripts/train_transfer.py --model basic --strategy full
```

模型名还可选 `resnet` 和 `dscnn`。脚本会阻止目标训练样本与验证、测试集出现完全相同的原尺寸灰度像素，核验标签映射和训练页来源声明；还需人工保证各数据集页面和书写批次独立。中断后添加 `--resume`。训练脚本保存训练历史和最佳、末轮权重；微调后的统一测试与曲线需在目标训练数据就绪后再完善并执行。本次并未运行任何目标域微调，也不提供微调结果。

本次公开测试指标来自源训练的既有远端记录；本机重新运行目标域推理和合成数据 smoke test。目标验证页参与过源模型权重选择，不能视为完全独立的源模型评估集。
