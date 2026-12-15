from pathlib import Path
import json
h=Path(__file__).resolve().parents[1];a=json.loads((h/'results/audit.json').read_text(encoding='utf8'));s=json.loads((h/'results/summary.json').read_text(encoding='utf8'))
rows=[]
for n,label in [('basic','BasicCNN'),('resnet','SmallResNet'),('dscnn','DS-CNN')]:
 d=s[n];p=lambda x:f'{100*x:.2f}%';rows.append(f"| {label} | {d['epoch']} | {p(d['source_test']['accuracy'])} | {p(d['target_validation']['top1'])} | {p(d['target_test']['top1'])} | {p(d['target_test']['top5'])} |")
table='| 模型 | 源域最优轮次 | 公开测试 Top-1¹ | 自写验证 Top-1 | 自写测试 Top-1 | 自写测试 Top-5 |\n|---|---:|---:|---:|---:|---:|\n'+'\n'.join(rows)
notes='¹ 公开测试结果为同一正式 checkpoint 既有的远端评估记录，本次未重新运行公开测试；自写验证及测试均在本机 RTX 4060 重新推理。源模型的 checkpoint 曾按照公开验证集和自写验证集的平均准确率选择，因此自写验证集不是完全独立于源模型选择的数据；自写测试未参与选模。'
(h/'data_audit.md').write_text('''# 数据完整性审计\n\n- 正式任务：CASIA-HWDB1.1，3,926 类；三模型 checkpoint 类别表、训练与验证书写者划分一致。\n- 从本地 GNT 索引核验：源训练 797,893、自源验证 140,786、源测试 234,228；源训练和验证书写者无交集，源测试有 60 个 GNT 文件。\n- 自写验证：391 张有效图，208 个类别。自写测试：303 张图，其中 302 张在类别映射内、171 个类别；“昕”不在类别表内，跳过 1 张。\n- `dataset/handwritten` 仅有 validation 和 test，未发现独立 train；两个分组每组都来自一张不同手写页面。未将验证/测试图片或页面拆分为训练集。\n- 在两个目标数据集间，按文件 SHA-256 及解码后原尺寸灰度像素 SHA-256 均未发现完全相同样本；这不排除同字相似或裁切变化，未进行源域与目标域逐像素查重。\n- 输入为灰度图，等比例缩放并居中填白至 64×64；使用 ToTensor 及均值、标准差均为 0.5 的归一化。目标图像尺寸、模式、按类别计数及缺失类别详见 `results/audit.json` 与目标类别 CSV。\n- 目标训练数据及其独立页面来源证明尚缺失，因此按要求只执行 Source-only；不使用 validation/test 微调。\n- 审计边界：项目当前 `dataset/handwritten` 目录，不等同于对电脑其他位置所有文件的穷尽搜索。\n''',encoding='utf8')
text='# 迁移与微调实验汇总\n\n'+table+'\n\n'+notes+'\n\n本机 CUDA 仅运行了三个源域模型的目标验证与测试推理，以及合成数据微调流程 smoke test。Head、Partial 和 Full 微调未开展：缺少独立目标训练页，因此无法判断最佳微调策略、过拟合或灾难性遗忘。测试仅来自一张书写页，样本覆盖有限，不足以推断更多书写者上的表现。\n\n各类别结果及每个样本的 Top-5 预测位于 `results/`；GPU 延迟为批大小 1 的模型前向计时，不含预处理及数据读取。\n'
(h/'experiment_summary.md').write_text(text,encoding='utf8')
section='''# 3.6 模型迁移与微调分析\n\n本实验考察在 CASIA-HWDB1.1 上训练的模型对自写汉字的跨域泛化能力。迁移学习利用源域学习得到的特征初始化目标域模型；在具备独立目标域训练数据后，可通过仅训练分类头、解冻最后一组特征提取层或微调整个网络，比较可训练参数量与跨域识别性能。\n\n本次核验发现，自写数据仅包含验证页和测试页，缺少独立训练页。为避免数据泄漏，未从验证或测试页抽取样本训练，故本次仅报告已训练源域模型的基线。所有模型使用相同的 3,926 类类别映射及 64×64 灰度输入；目标图像等比例缩放、居中填充并归一化。\n\n'''+table+'\n\n'+notes+'''\n\n在本次自写测试页中，BasicCNN、SmallResNet 和 DS-CNN 分别正确识别 263、267 和 271 个样本（共 302 个有效样本）。这些结果说明三种源域模型均具有一定的跨域识别能力，但本次测试仅覆盖一张手写页，不能据此概括不同书写者的表现。自写验证页参与了源模型权重选择，比较验证准确率时应考虑这一点。由于尚未开展目标域微调，暂不能比较不同微调策略或判断过拟合、灾难性遗忘；需补充与验证页、测试页独立的手写训练页后再开展实验。\n'''
(h/'section_3_6.md').write_text(section,encoding='utf8')
