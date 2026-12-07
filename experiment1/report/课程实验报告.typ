// 在本目录运行：typst compile 课程实验报告.typ
// 在 info 中填写封面信息，然后替换正文中的填写提示。
#let info = (
  title: "作业1：基于 CNN 实现手写汉字图像分类",
  english-title: "Handwritten Chinese Character Image Classification with CNNs",
  college: "民航学院",
  name: "杨君亿",
  student-id: "2024304010",
  course: "计算机视觉与深度学习",
  course-code: "U10M11118.01",
  semester: "2026-2027秋季",
  supervisor: "王鹏 索伟",
  date: "2026年12月1日",
)

#set document(title: info.title, author: info.name)
#set page(
  paper: "a4",
  margin: (left: 2.8cm, right: 2.8cm, top: 2.5cm, bottom: 2.5cm),
  numbering: none,
)

#let body-size = 12pt * 72 / 72.27
#let baseline-step = 19.502pt
#set text(
  font: ("Times New Roman", "SimSun"),
  size: body-size,
  top-edge: 0.88em,
  bottom-edge: -0.12em,
  lang: "zh",
  region: "CN",
)
#set par(
  justify: true,
  first-line-indent: (amount: 2em, all: true),
  leading: baseline-step - body-size,
  spacing: baseline-step - body-size,
)
#set heading(numbering: "1.1.1")
#show heading.where(level: 1): set text(font: "SimHei", size: 14pt, weight: "regular")
#show heading.where(level: 2): set text(font: "SimHei", size: body-size, weight: "regular")
#show heading.where(level: 3): set text(font: "SimHei", size: body-size, weight: "regular")
#show heading.where(level: 1): set block(above: 30pt, below: 20.9pt)
#show heading.where(level: 2): set block(above: 24.3pt, below: 15.277pt)
#show heading.where(level: 3): set block(above: 24.3pt, below: 15.277pt)
#set figure(gap: 0.65em)
#show figure.caption: set text(size: 10.5pt)
#show figure.caption: set par(first-line-indent: 0pt, leading: 0.4em, spacing: 0pt)
#show figure: set block(above: 0.8em, below: 0.8em)
#show figure.where(kind: table): set figure.caption(position: top)
#set math.equation(numbering: "(1)")

// 封面
#align(center)[
  #set par(first-line-indent: 0pt)
  #v(1cm)
  #image("NWPU_logo.jpg", width: 5cm)
  #v(0.3cm)
  #text(font: "SimHei", size: 22pt, info.title)
  #v(0.3cm)
  #text(size: 16pt, info.english-title)
]
#v(1fr)

#align(center)[
  #set par(first-line-indent: 0pt)
  #set text(size: 14pt)
  #table(
    columns: (0.5fr, 1.5fr),
    align: (right, left),
    stroke: none,
    inset: (x: 0pt, y: 8pt),
    column-gutter: 0.5cm,
    [#text(font: "SimHei")[学　　院：]], [#info.college],
    [#text(font: "SimHei")[姓　　名：]], [#info.name],
    [#text(font: "SimHei")[学　　号：]], [#info.student-id],

    [#text(font: "SimHei")[课　　程：]], [#info.course],
    [#text(font: "SimHei")[课程代码：]], [#info.course-code],
  
    [#text(font: "SimHei")[学　　期：]], [#info.semester],
    [#text(font: "SimHei")[指导教师：]], [#info.supervisor],
    
  )
]

#v(1fr)
#align(center, text(size: 14pt, info.date))

// 目录页
#pagebreak()
#outline(
  title: align(center, text(font: "SimHei", size: 16pt, weight: "regular")[目录]),
  indent: 1.5em,
  depth: 3,
)

// 目录页


// 正文从第 1 页开始，每章单独起页。
#set page(numbering: "1", number-align: center)
#counter(page).update(1)
#show heading.where(level: 1): it => {
  pagebreak(weak: true)
  it
}

= 引言

== 研究目标


本实验旨在研究卷积神经网络在手写汉字图像识别任务中的应用，通过构建不同结构的 CNN 模型，实现对手写汉字的自动分类与识别，并分析不同网络结构及训练策略对模型性能的影响。具体工作如下：

（1）实现手写汉字图像的自动分类识别。 基于 CASIA-HWDB1.1 公开手写汉字数据集，选取 20 个常用汉字类别，完成数据解析、筛选、预处理及数据集构建，利用 PyTorch 搭建卷积神经网络，实现对单个手写汉字图像的自动分类。

（2）研究不同 CNN 网络结构对识别性能的影响。分别设计普通卷积神经网络、小型残差网络和深度可分离卷积网络，在相同数据集及训练条件下开展对比实验，从分类准确率、模型参数量、训练时间和推理速度等方面分析不同网络结构的性能特点，研究网络结构设计与识别效果之间的关系。

（3）分析不同归一化方法对模型训练的影响。通过对比 Batch Normalization 和 Layer Normalization 在不同批大小条件下的训练表现，研究不同归一化方法对模型收敛速度、分类准确率及训练稳定性的影响，分析归一化方法对 Batch Size 变化的敏感程度。

（4）构建完整的手写汉字检测与识别系统。 将字符区域检测、图像裁剪及 CNN 分类模型相结合，实现从整页手写汉字图像中自动定位字符区域并识别汉字类别。通过自行书写和标注的手写页面，对字符检测和分类识别效果进行测试，分析模型在实际手写场景中的适应能力及存在的问题。

#[
  #show heading: set block(above: 14pt, below: 6pt)
  #show figure: set block(above: 6pt)
  == 实验流程

  #figure(
    image("figures/experiment_flow.svg", width: 83%, alt: "数据准备后分为单字识别对照实验和整页检测识别两条路径，最终汇入测试与结果分析。"),
    caption: [手写汉字检测与识别实验流程],
  ) <fig:experiment-flow>
]

= 实验数据与可视化

== 公开训练数据

实验使用的公开训练数据为中科院自动化所发布的 CASIA-HWDB1.1 脱机手写汉字数据集，包含 3,755 个常用汉字类别，每个汉字类别包含约 300 个手写样本。本实验选取其中的 20 个常用汉字类别：一、二、三、十、口、日、目、田、中、山、木、本、人、入、大、天、太、土、士、王，共计 300 名书写者的 5,986 张单字样本。

实验数据处理分为三个阶段。首先，读取 CASIA-HWDB1.1 数据集的 `.gnt` 二进制文件，按结构体 `<I2sHH` 解析每条记录的长度、2 字节 GB2312 编码以及图像的宽和高，保留目标 20 个汉字类别的样本，并将灰度像素还原为单通道 PNG 图片。随后，按书写者进行划分，将 240 名书写者按照 `85 : 15` 的比例划分为训练集和验证集，其中训练集共 204 人 4,076 张，验证集共 36 人 717 张，另外 60 名书写者的 1,193 张样本作为独立测试集。最后，对图像进行标准化和增强操作：先经边缘核验确保图像统一为白底黑字，再通过等比例缩放与居中白色填充策略将图像统一至 `64 × 64`。训练阶段使用 `RandomAffine` 对训练集图像进行随机旋转（`±8°`）、平移（`±5%`）和缩放（`0.95 ~ 1.05`）增强，随后经 `ToTensor` 与 `Normalize(mean = 0.5, std = 0.5)` 将像素值映射到 `[-1, 1]` 区间，最终输入张量的形状为 `(1, 64, 64)`。
#figure(
  image("figures/preprocessing_examples.png", width: 80%),
  caption: [CASIA-HWDB1.1 单字样本预处理与数据增强效果示例],
) <fig:preprocessing>

#figure(
  table(
    columns: (1.2fr, 1fr, 1.2fr, 1.4fr),
    align: center,
    stroke: none,
    inset: (x: 4pt, y: 6pt),
    table.hline(stroke: 0.8pt),
    table.header([数据划分], [书写者数量], [样本总数], [单类样本数范围]),
    table.hline(stroke: 0.5pt),
    [训练集（Train）], [204], [4,076], [203 \~ 204],
    [验证集（Val）], [36], [717], [35 \~ 36],
    [测试集（Test）], [60], [1,193], [58 \~ 60],
    table.hline(stroke: 0.5pt),
    [合计], [300], [5,986], [297 \~ 300],
    table.hline(stroke: 0.8pt),
  ),
  caption: [CASIA-HWDB1.1 公开数据集划分统计],
) <tab:public-dataset> 

== 自写验证集与测试集

分别写了两页手写汉字样本，作为验证集和测试集。使用labelme工具对每页手写汉字图像进行标注，生成字符边框和类别标签的json文件。同样将字符图像的像素值映射到[-1,1]区间，输入张量的形状统一为(1,64,64)。

#figure(
  image("/assets/image.png",width:90%),
  caption:"手写验证集及其标注结果"
)

#figure(
  image("/assets/image-1.png",width:90%),
  caption:"手写测试集及其标注结果"
)
// 插图示例：将图片路径替换为报告目录下的相对路径。
// #figure(image("figures/sample.png", width: 80%), caption: [手写样本及逐字标注]) <fig:sample>
// 在正文中用 @fig:sample 引用该图。

= 实验模型设计与模型性能分析



== CNN卷积神经网络

=== 模型设计
CNN卷积神经网络通过权值共享和局部连接的方式，能够有效提取手写汉字图像中的特征，从而由浅入深地学习从局部笔画边缘到全局结构布局的多尺度判别表示。本实验中的基础CNN卷积神经网络由特征提取主干和分类头两大部分顺序连接而成，输入为尺寸 (1,64,64) 的单通道灰度图像，输出为20个汉字类别的预测得分，总参数量为289460。



#figure(
  image("figures/basic_cnn_pointnet_style.svg",width:100%),caption:"基础CNN卷积神经网络的结构"
) <fig:basic-cnn-arch>

#figure(
  table(
    columns: (0.9fr, 1.1fr, 2.2fr, 1.3fr),
    align: center,
    stroke: none,
    inset: (x: 4pt, y: 6pt),
    table.hline(stroke: 0.8pt),
    table.header([阶段], [模块名称], [核心操作], [输出张量形状（C×H×W）]),
    table.hline(stroke: 0.5pt),
    [输入], [Input], [归一化单通道灰度图], [`1 × 64 × 64`],
    [特征提取], [`ConvBlock 0`], [`2 × (Conv 3×3 + BN + ReLU)` + `MaxPool 2×2`], [`32 × 32 × 32`],
    [特征提取], [`ConvBlock 1`], [`2 × (Conv 3×3 + BN + ReLU)` + `MaxPool 2×2`], [`64 × 16 × 16`],
    [特征提取], [`ConvBlock 2`], [`2 × (Conv 3×3 + BN + ReLU)` + `MaxPool 2×2`], [`128 × 8 × 8`],
    [分类头], [全局池化与展平], [`AdaptiveAvgPool2d(1×1)` + `Flatten`], [`128`],
    [分类头], [线性分类层], [`Dropout(0.2)` + `Linear(128 → 20)`], [`20`],
    table.hline(stroke: 0.8pt),
  ),
  caption: [BasicCNN 逐层结构与输出维度],
) <tab:basic-cnn-layers>

特征提取部分由三个级联的 ConvBlock 模块（ConvBlock 0 ~ 2）组成，每个模块内部均包含两层3 × 3 卷积（stride = 1, padding = 1, bias = False） 、BatchNorm2d 批归一化和 ReLU 激活函数，以及一个 2 × 2 的最大池化层（MaxPool2d，stride = 2）。经过这三个模块后，特征图的通道数逐级扩展（1 → 32 → 64 → 128），空间分辨率逐级减半（64×64 → 32×32 → 16×16 → 8×8）。其中，浅层的 ConvBlock 0 保留了较高的空间分辨率，主要捕捉横、竖、撇、捺等局部笔画边缘。中深层的 ConvBlock 1 和 ConvBlock 2 则通过下采样扩大感受野并增加通道数，逐步将局部笔画特征组合成汉字的部件与整体结构语义。在模块内部，采用双层 3 × 3 卷积替代单层 5 × 5 卷积，能够在保持等效感受野的前提下减少参数量，并通过两次 ReLU 激活增强模型的非线性表征能力。同时，由于卷积后的 BatchNorm2d 已包含可学习的平移偏置项，卷积层设置 bias = False 以避免冗余参数。

分类头部分接收 (128, 8, 8) 高维特征图，首先通过自适应全局平均池化层 AdaptiveAvgPool2d(1, 1) 对每个通道的 8 × 8 空间特征分别求均值，并经 Flatten 操作展平为 128 维全局特征向量。与直接将 (128, 8, 8) 展平为 8,192 维后接入大尺寸全连接层相比，全局平均池化将分类头参数量大幅压缩至 2,580 ，在降低过拟合风险的同时增强了模型对字符轻微平移的鲁棒性。随后，特征向量经过失活率为 0.2 的 Dropout 层进行正则化，以随机抑制部分通道响应、减弱特征间的共适应现象。最后通过全连接层 Linear(128, 20) 将全局特征线性映射为 20 个汉字类别的预测得分，用于后续交叉熵损失计算与类别判别。

=== 实验参数设置

为方便实验结果的复现，以及不同CNN网络结构的性能对比，实验统一设置输入尺寸和batch size、训练轮数、随机种子、优化器类型、学习率调度器、损失函数、正则化方法和数据增强策略等超参数配置。
#figure(
  {
    set text(size: 13pt)
    table(
      columns: (0.9fr, 1.55fr, 1.85fr),
      align: center,
      stroke: none,
      inset: (x: 4pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([参数类别], [参数名称], [配置值]),
      table.hline(stroke: 0.5pt),
      [输入与批次], [输入尺寸 / Batch Size], [`(1, 64, 64)` / `128`],
      [训练预算], [训练轮数 / 随机种子], [`50 epochs` / `seed = 42`],
      [优化器], [Optimizer / Weight Decay], [`AdamW` / `1e-4`],
      [学习率调度], [学习率 / 调度器 / 最小学习率], [`1e-3` / `CosineAnnealingLR` / `1e-5`],
      [损失与正则], [损失函数 / Dropout], [`CrossEntropyLoss` / `0.2`],
      [数据增强], [训练集 `RandomAffine`], [旋转 `±8°`、平移 `±5%`、缩放 `0.95 ~ 1.05`],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [BasicCNN 模型训练超参数配置],
) <tab:cnn-hyperparams>

#figure(
  {
    set text(size: 10pt)
    table(
      columns: (1.0fr, 1.3fr, 2.0fr),
      align: center,
      stroke: none,
      inset: (x: 4pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([类别], [项目], [配置信息]),
      table.hline(stroke: 0.5pt),
      [硬件环境], [GPU / CPU 线程数], [NVIDIA GeForce RTX 4060 Laptop GPU / 16 ],
      [操作系统], [OS], [Windows 11],
      [运行环境], [Python / PyTorch / CUDA], [`3.13.5` / `2.14.1+cu130` / `CUDA 13.0`],
      [依赖库], [视觉与科学计算], [`torchvision`、`Pillow`、`NumPy`、`Matplotlib`],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [实验软硬件环境配置],
) <tab:env>

=== 实验结果与性能分析

按上述实验参数设置，在CASIA-HWDB1.1数据集的20个字类上进行训练，共完成 50 个 epoch 的迭代优化与评估。现从训练收敛过程、测试集精度与推理效率、特征图演化及典型错误四个方面对基础CNN卷积神经网络的性能进行分析。

1. *训练收敛过程与时间开销*

在前 10 个 epoch 内模型快速收敛，第 10 轮时验证集准确率已达到 92.33%。在中期阶段由于学习率仍处于较高区间，验证集出现过若干次明显抖动。随后随着 `CosineAnnealingLR` 将学习率逐步退火至 `3e-4` 以下，第 35 轮起验证曲线明显平稳。最优权重出现在第 41 轮，此时验证准确率达到最高值 *97.49%*，训练集准确率为 98.68%。至第 50 轮时训练与验证准确率分别为 98.80% 与 97.35%，未出现严重过拟合。时间开销方面，50 轮纯训练总耗时 182.19 s，训练与验证总耗时 206.93 s。

#figure(
  image("figures/basic_cnn_error.png", width: 82%),
  caption: [BasicCNN 训练与验证分类错误率变化曲线],
) <fig:basic-cnn-error>

2. *测试集整体指标与推理效率*

在测试集及自写裁剪测试字上对第41轮的最优权重进行评估。 在测试集上正确识别 1,148 张、误判 45 张，取得 *96.23%* 的 Top-1 准确率，Macro Precision、Macro Recall 与 Macro F1 分别为 96.33%、96.22% 与 96.22%，各类别整体表现均衡。在自写验证集与自写测试集上分别取得了 *98.50%*（197/200）与 *100.00%*（200/200）的高准确率，体现出良好的跨书写者泛化能力。在相同设备下测量 `batch_size = 1` 的单字纯前向推理延迟，平均耗时仅 *0.889 ms*，可以满足实时识别需求。

#figure(
  {
    set text(size: 10pt)
    table(
      columns: (1.5fr, 1.3fr, 1.5fr, 1.3fr),
      align: center,
      stroke: none,
      inset: (x: 4pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header([评估指标], [实测结果], [效率指标], [实测结果]),
      table.hline(stroke: 0.5pt),
      [测试集 Top-1 准确率], [`96.23%`（1148/1193）], [模型参数量], [`289,460`],
      [Macro Precision / Recall], [`96.33%` / `96.22%`], [平均每轮训练时间], [`3.64 s/epoch`],
      [Macro F1 / Test Loss], [`96.22%` / `0.1357`], [最佳验证轮次], [`Epoch 41`（`97.49%`）],
      [自写验证 / 测试集 Top-1], [`98.50%` / `100.00%`], [单字推理延迟（均值/中位）], [`0.889 ms` / `0.816 ms`],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [BasicCNN 综合性能与计算开销汇总],
) <tab:basic-cnn-metrics>

3. *特征图演化与形近字错误分析*

为直观观察网络内部的特征提取过程，选取“一、中、本、土” 4 个测试样本在各 `ConvBlock` 阶段响应最强的特征图通道。可以看到，浅层 `ConvBlock 0`（`32×32`）清晰保留了汉字的笔画边缘与骨架轮廓。中层 `ConvBlock 1`（`16×16`）开始分离出横、竖及交叉等局部部件响应。深层 `ConvBlock 2`（`8×8`）则进一步抽象为低分辨率的高层语义热区，逐步完成由局部笔画到类别判别的过渡。

#figure(
  image("figures/basic_cnn_feature_maps.png", width: 92%),
  caption: [BasicCNN 各卷积块高响应特征图可视化示例],
) <fig:basic-cnn-fmaps>

进一步结合公开测试集的混淆矩阵与各类别准确率可知，“三”（60/60）与“天”（59/59）达到 100% 准确率，其余 14 个汉字位于 96.6% \~ 98.3% 之间。识别短板主要集中在少数结构高度相似的形近字上，其中“土”准确率最低（81.36%，48/59），误判的 11 个样本全部被预测为“士”，其次为“日”（88.33%，5 个误判为“目”）与“士”（93.33%，4 个误判为“土”）。在全部 45 个测试错误中，“土 ↔ 士”的混淆共占 15 例（33.3%），“日 ↔ 目”占 6 例，“人 ↔ 入”与“木 ↔ 本”各占 3 例。这主要是因为“土”与“士”仅在上下两横的长度比例上存在细微差异，而 `BasicCNN` 末端采用 `AdaptiveAvgPool2d(1, 1)` 将 `8×8` 特征图直接全局平均，弱化了空间位置与笔画比例信息，从而限制了对该类细粒度形近字的区分能力。

#figure(
  grid(
    columns: 2,
    gutter: 0.8em,
    image("figures/basic_cnn_confusion_matrix.png", width: 100%),
    image("figures/basic_cnn_per_class_accuracy.png", width: 100%),
  ),
  caption: [BasicCNN 测试集混淆矩阵与各类别准确率],
) <fig:basic-cnn-cm>

=== 手写卷积验证

为深入理解卷积神经网络底层前向与反向传播的数值计算过程，在不依赖 PyTorch 自动求导，基于纯 NumPy 完整实现了卷积层、最大池化层、`ReLU` 激活、全局平均池化、全连接层以及数值稳定的交叉熵损失函数，并串联构建了端到端手写网络。

分别以中心差分数值梯度和 PyTorch 自动求导作为基准，对单层算子与端到端网络的前向输出及反向梯度进行逐元素核对。可以看出，手写算子与 PyTorch 框架输出及梯度的最大绝对误差均在 `1e-17 ~ 1e-14` 的机器精度量级，与有限差分数值梯度的误差亦在 `1e-10 ~ 1e-9` 量级，充分验证了手写前向与反向传播推导的正确性。

#figure(
  {
    set text(size: 9.5pt)
    table(
      columns: (1.2fr, 1.5fr, 1.3fr, 1.3fr),
      align: center,
      stroke: none,
      inset: (x: 4pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([核对对象], [验证量], [vs PyTorch 最大绝对误差], [vs 数值梯度最大绝对误差]),
      table.hline(stroke: 0.5pt),
      [`ManualConv2d`], [前向输出 $Y$], [`0.0`], [—],
      [`ManualConv2d`], [输入梯度 $d X$ / 权重梯度 $d W$], [`4.44e-16` / `7.11e-15`], [`3.54e-09` / `4.53e-09`],
      [`ManualConv2d`], [偏置梯度 $d b$], [`5.33e-15`], [—],
      [`ManualMaxPool2d`], [前向输出 $Y$ / 输入梯度 $d X$], [`0.0` / `0.0`], [`—` / `5.82e-10`],
      [端到端 `ManualCNN`], [Loss / Logits / $d X$], [`4.00e-14` / `8.88e-16` / `2.43e-17`], [—],
      [端到端 `ManualCNN`], [`conv1 dW` / `conv2 dW` / `fc dW`], [`2.22e-16` / `6.66e-16` / `5.55e-16`], [—],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [纯 NumPy 手写 CNN 算子前向与反向梯度核对结果],
) <tab:manual-grad-check>

=== HOG 手工特征与 MLP 方案对照

为与端到端自动学习特征的卷积神经网络形成传统视觉方案对照，本节在 `train_hog_mlp.py` 中基于纯 NumPy 手工实现了方向梯度直方图（HOG）特征提取器：对标准化后的 `64 × 64` 灰度字图计算中心差分梯度幅值与无向梯度角，按 `8 × 8` 像素划分网格并统计 9 个方向 bin（线性插值投票），再以 `2 × 2` 网格组成重叠块做 `L2-Hys` 归一化，最终得到 `1,764` 维固定长度的 HOG 特征向量。随后将其输入三层全连接多层感知机（`1764 → 256 → 128 → 20`，含 `BatchNorm1d`、`ReLU`、`Dropout` 与 Softmax 交叉熵损失，参数量 `488,084`），复用相同的 20 类训练集与测试集开展速度、准确率及形近字错例对比。

#figure(
  {
    set text(size: 9.5pt)
    table(
      columns: (1.5fr, 1.3fr, 1.3fr),
      align: center,
      stroke: none,
      inset: (x: 4pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header([对比指标], [`HOG + MLP`（手工特征）], [`BasicCNN`（端到端 CNN）]),
      table.hline(stroke: 0.5pt),
      [特征维度 / 模型参数量], [`1,764` 维 / `488,084`], [`(1, 64, 64)` / `289,460`],
      [特征提取 + 50 轮训练耗时], [`62.55 s`（HOG）+ `5.05 s`（MLP）], [`182.19 s`],
      [最佳验证轮次（准确率）], [Epoch 6（`92.61%`）], [*Epoch 41（`97.49%`）*],
      [单字推理耗时], [`0.795 ms`（HOG）+ `0.451 ms` = `1.246 ms`], [*`0.889 ms`*],
      [公开测试集 Top-1 / Macro F1], [`89.19%` / `89.14%`], [*`96.23%` / `96.22%`*],
      [自写验证 / 测试集 Top-1], [`96.50%` / `98.00%`], [*`98.50%` / `100.00%`*],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [手工特征 HOG + MLP 与 BasicCNN 性能及速度对比],
) <tab:hog-vs-cnn>

#figure(
  image("figures/hog_mlp_confusion_matrix.png", width: 66%),
  caption: [HOG + MLP 公开测试集混淆矩阵],
) <fig:hog-cm>

对比结果揭示了手工特征与端到端 CNN 的本质差异：第一，在速度方面，由于固定 HOG 特征无需反向传播更新，50 轮 MLP 训练仅耗时 5.05 s；单字推理时 CPU 提取 HOG（0.795 ms）加 GPU 前向（0.451 ms）合计 `1.246 ms`，略慢于纯 GPU 前向的 `BasicCNN`（0.889 ms）。第二，在准确率方面，虽然在笔迹较工整的自写测试集上 `HOG + MLP` 能达到 98.00%，但在书写风格多变的公开测试集上仅为 *89.19%*，比 `BasicCNN`（96.23%）低 7.04 个百分点，说明固定网格直方图对书写倾斜、笔画偏移的容忍度远不如卷积网络。第三，在形近字错例上，`HOG + MLP` 在公开测试集的高频混淆依次为“日 ↔ 目”（15 例，其中 `日→目` 12 例）、“土 ↔ 士”（14 例）、“木 ↔ 本”（10 例）、“日 ↔ 田”（7 例）与“三 ↔ 二”（5 例）；固定 `8 × 8` 网格统计难以分辨跨网格微移的内部横画数量（如“日/目”“二/三”）与局部短横（“木/本”），而 CNN 借助多尺度卷积核与池化实现了明显更优的拓扑结构判别能力。

== ResNet 残差网络

=== 模型设计

基础CNN卷积神经网络虽然取得了 96.23% 的测试集准确率，但在“土/士”“日/目”等细粒度形近字上仍存在较多混淆。其原因之一在于纯顺序堆叠的卷积与池化层在逐级抽象过程中容易衰减浅层的笔画边缘与比例信息。为此，本节构建了一个参数量相近的小型残差网络，通过引入跨层跳跃连接（Shortcut Connection）实现浅层笔画特征与深层语义特征的直接复用。

采用与基础CNN卷积神经网络完全一致的输入尺度 `(1, 64, 64)`、通道递增（`32 → 64 → 128`）、空间下采样（`64×64 → 32×32 → 16×16 → 8×8`）以及分类头结构（`AdaptiveAvgPool2d(1×1)` + `Dropout(0.2)` + `Linear(128, 20)`），总参数量为 310,452。

在每个 `ResidualBlock` 内部，主分支由两层 `3 × 3` 卷积（`padding = 1, bias = False`）与 `BatchNorm2d` 构成，其中第一层卷积采用 `stride = 2` 替代独立的 `MaxPool2d` 完成空间下采样，第二层采用 `stride = 1`。跳跃分支则通过 `1 × 1` 卷积（`stride = 2, bias = False`）与 `BatchNorm2d` 对齐空间尺寸和通道维度，随后将主分支输出与捷径输出逐元素相加并经 `ReLU` 激活（即 $y = "ReLU"(F(x) + W_s x)$）。该设计一方面保留了与基础CNN卷积神经网络同等粒度的特征金字塔尺度，另一方面借助恒等、线性投影通路缓解梯度衰减，使深层特征图能够直接融合低层笔画几何信息，从而提升对形近字的判别稳定性。

#figure(
  image("figures/resnet_pointnet_style.svg", width:100%),
  caption: [SmallResNet 网络结构示意图],
) <fig:resnet-arch>

#figure(
  table(
    columns: (0.9fr, 1.1fr, 2.2fr, 1.3fr),
    align: center,
    stroke: none,
    inset: (x: 4pt, y: 5pt),
    table.hline(stroke: 0.8pt),
    table.header([阶段], [模块名称], [核心操作], [输出张量形状（C×H×W）]),
    table.hline(stroke: 0.5pt),
    [输入], [Input], [归一化单通道灰度图], [`1 × 64 × 64`],
    [初始特征], [Stem], [`Conv 3×3 (s=1) + BN + ReLU`], [`32 × 64 × 64`],
    [残差提取], [`ResidualBlock 0`], [主分支 `2×Conv 3×3 (s=2, 1)` + `1×1` 捷径], [`32 × 32 × 32`],
    [残差提取], [`ResidualBlock 1`], [主分支 `2×Conv 3×3 (s=2, 1)` + `1×1` 捷径], [`64 × 16 × 16`],
    [残差提取], [`ResidualBlock 2`], [主分支 `2×Conv 3×3 (s=2, 1)` + `1×1` 捷径], [`128 × 8 × 8`],
    [分类头], [全局池化与展平], [`AdaptiveAvgPool2d(1×1)` + `Flatten`], [`128`],
    [分类头], [线性分类层], [`Dropout(0.2)` + `Linear(128 → 20)`], [`20`],
    table.hline(stroke: 0.8pt),
  ),
  caption: [SmallResNet 逐层结构与输出维度],
) <tab:resnet-layers>


=== 实验参数设置
为严格控制实验变量，实验结果仅反映残差网络结构差异带来的性能变化，训练超参数设置与基础卷积神经网络保持一致。

=== 实验结果与性能分析

1. *训练收敛过程与稳定性分析*

模型在第 5 轮即迅速将验证准确率提升至 91.49%，但在训练中期验证集准确率出现了剧烈抖动。这主要是因为初期较高的学习率（`1e-3`）配合双分支 `BatchNorm` 统计量更新容易在个别批次发生偏移。直到第 28 轮后随着学习率余弦退火下降，验证曲线才逐渐趋于平稳。最优权重出现在第 37 轮，此时验证准确率为 97.21%。50 轮纯训练总耗时 202.37 s，训练与验证总耗时 229.92 s。

#figure(
  image("figures/resnet_small_error.png", width: 82%),
  caption: [SmallResNet 训练与验证分类错误率变化曲线],
) <fig:resnet-small-error>

2. *测试集整体指标与效率对比*

在公开测试集与手写验证/测试集上对最优权重进行评估。`SmallResNet` 在公开测试集上正确识别 1,142 张、误判 51 张，取得 *95.73%* 的 Top-1 准确率与 *95.71%* 的 Macro F1。在手写验证集与测试集上分别取得 *98.00%*（196/200）与 *99.50%*（199/200）的准确率。在同设备下测量 `batch_size = 1` 的单字纯前向推理延迟，平均耗时为 *2.165 \~ 3.267 ms*，受限于额外的跳跃分支算子开销，推理速度较 `BasicCNN`有所增加。

#figure(
  {
    set text(size: 10pt)
    table(
      columns: (1.5fr, 1.3fr, 1.5fr, 1.3fr),
      align: center,
      stroke: none,
      inset: (x: 4pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header([评估指标], [实测结果], [效率指标], [实测结果]),
      table.hline(stroke: 0.5pt),
      [公开测试集 Top-1 准确率], [`95.73%`（1142/1193）], [模型参数量], [`310,452`],
      [Macro Precision / Recall], [`95.76%` / `95.72%`], [平均每轮训练时间], [`4.05 s/epoch`],
      [Macro F1 / Test Loss], [`95.71%` / `0.1409`], [最佳验证轮次], [`Epoch 37`（`97.21%`）],
      [自写验证 / 测试集 Top-1], [`98.00%` / `99.50%`], [单字推理延迟（均值/中位）], [`3.267 ms` / `3.250 ms`],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [SmallResNet 综合性能与计算开销汇总],
) <tab:resnet-small-metrics>

3. *混淆矩阵与典型错误案例分析*

由公开测试集混淆矩阵与各类别准确率可知，相比 `BasicCNN`，`SmallResNet` 将“土”的类别准确率从 81.36% 提升至 *86.44%*（`土 → 士` 错例由 11 例降至 7 例），但“士”（90.00%）和“日”（85.00%）略有回落，总体准确率（95.73%）略低于 `BasicCNN`（96.23%）。在全部 51 个公开测试错误中，产生混淆的主要为“土 ↔ 士”（12 例）、“日 ↔ 目”（5 例）、“日 ↔ 田”（4 例）、“人 ↔ 入”（3 例）与“木 ↔ 本”（3 例）。

#figure(
  grid(
    columns: 2,
    gutter: 0.8em,
    image("figures/resnet_small_confusion_matrix.png", width: 100%),
    image("figures/resnet_small_per_class_accuracy.png", width: 100%),
  ),
  caption: [SmallResNet 公开测试集混淆矩阵（左）与各类别准确率（右）],
) <fig:resnet-small-cm>

@fig:resnet-small-cases 选取了 6 个典型误判样本。可以观察到，当书写存在连笔或笔画长度比例接近时（如第 1 例“土”上横偏长、第 5 例“士”上下横近乎等长），模型极易在“土/士”之间摇摆；第 2、3 例“日”因内部连笔折转被误判为“田”或“目”；第 4 例“木”因竖笔末尾带回锋撇钩被误判为“本”；第 6 例自写测试集唯一错例“大”被低置信度（47.9%）误判为“太”。结合结构分析，`SmallResNet` 在下采样跳跃中使用了 `stride = 2` 的 `1 × 1` 卷积，隔行隔列的跳采方式容易丢失细窄笔画，且每阶段仅 1 个残差块尚未充分发挥深层特征精炼的优势，这为后续改进残差结构提供了明确方向。

#figure(
  image("figures/resnet_small_error_cases.png", width: 95%),
  caption: [SmallResNet 典型误判样本案例展示],
) <fig:resnet-small-cases>

为进一步剖析误判样本在残差网络内部的特征演化与逐层组合过程，@fig:resnet-small-fmaps 展示了上述 4 个典型错例（“土→士”“日→目”“木→本”“大→太”）从输入图像经过 `Stem (64×64)`、`ResBlock0 (32×32)`、`ResBlock1 (16×16)` 到 `ResBlock2 (8×8)` 的高响应通道变化。在浅层阶段（`Stem` 与 `ResBlock0`），网络能够完整保留笔画边缘与骨架走势。但随着残差块逐级进行 `stride = 2` 下采样，局部笔画响应在 `ResBlock1` 中开始向交叉点、折转处等部件级区域聚集，到 `ResBlock2 (8×8)` 时进一步组合为粗粒度的语义热区。例如，“土→士”在 `8×8` 特征图上已难以分辨上下横画的长度差异，“大→太”在 `ResBlock2` 中仅表现为中心交叉区域的团状高响应。这也印证了在 `SmallResNet` 中改进下采样方式与增强高分辨率特征精炼的必要性。

#figure(
  image("figures/resnet_small_error_fmaps.png", width: 90%),
  caption: [SmallResNet 典型错例各阶段特征图演化与组合过程],
) <fig:resnet-small-fmaps>

=== ResNet 残差模型结构优化
初版ResNet虽然改善了“土”的识别，但存在中期验证集准确率剧烈波动、整体准确率低等问题，需要对网络结构进行一定优化。为了解决原ResNet网络在下采样跳跃中隔行隔列的方式易丢失细窄笔画的问题，采用AvgPool2d(2x2)和1x1 conv(stride=1)，让跳跃分支能够看全2x2区域内的所有像素。同时将每个阶段从1个残差块扩展到2个残差块，让残差结构能够真正发挥深层特征复用和稳定训练的作用。

在保持数据集划分、输入尺寸 `(1, 64, 64)` 与 50 epochs 完全不变的条件下，对改进后的 `SmallResNetV2`（总参数量 698,420）进行训练与测试。

实测结果表明，结构优化带来了显著提升。首先，训练稳定性大幅改善，消除了初版在训练中期的剧烈抖动，第 6 轮起验证准确率即稳定在 92.75% 以上，并在第 27 轮（`Epoch 27`）即收敛至最佳验证准确率 *97.35%*（50 轮纯训练总耗时 188.87 s，平均 3.78 s/epoch）。其次，公开测试集 Top-1 准确率提升至 *96.31%*（1,149/1,193，Macro F1 为 96.31%，测试损失降至 0.1285），超越 `BasicCNN`（96.23%）与初版 `SmallResNet`（95.73%），同时高频错例“土 ↔ 士”进一步降至 10 例（`土 → 士` 仅 4 例）。最后，在自写测试集上保持 *99.50%*（199/200）的准确率，此前初版误判的 `test_r08_c10`（“大”）已恢复正确识别，单字推理延迟也由 3.267 ms 优化至 2.165 ms。
#figure(
  image("figures/resnet_v2_error.png", width: 82%),
  caption: [SmallResNetV2 训练与验证分类错误率变化曲线],
) <fig:resnet-v2-error>

#figure(
  {
    set text(size: 9.5pt)
    table(
      columns: (1.4fr, 1.0fr, 1.0fr, 1.1fr),
      align: center,
      stroke: none,
      inset: (x: 4pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([对比指标], [`BasicCNN`], [`SmallResNet`（初版）], [`SmallResNetV2`（优化）]),
      table.hline(stroke: 0.5pt),
      [参数量], [`289,460`], [`310,452`], [`698,420`],
      [最佳验证轮次（准确率）], [Epoch 41（`97.49%`）], [Epoch 37（`97.21%`）], [*Epoch 27（`97.35%`）*],
      [平均每轮训练时间], [`3.64 s/epoch`], [`4.05 s/epoch`], [`3.78 s/epoch`],
      [公开测试集 Top-1 / F1], [`96.23%` / `96.22%`], [`95.73%` / `95.71%`], [*`96.31%` / `96.31%`*],
      [自写验证 / 测试集 Top-1], [`98.50%` / `100.00%`], [`98.00%` / `99.50%`], [`97.50%` / `99.50%`],
      [单字推理延迟（均值）], [`0.889 ms`], [`3.267 ms`], [`2.165 ms`],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [SmallResNetV2 与前序模型性能及开销对比],
) <tab:resnet-v2-compare>

#figure(
  grid(
    columns: 2,
    gutter: 0.8em,
    image("figures/resnet_v2_confusion_matrix.png", width: 100%),
    image("figures/resnet_v2_per_class_accuracy.png", width: 100%),
  ),
  caption: [SmallResNetV2 公开测试集混淆矩阵（左）与各类别准确率（右）],
) <fig:resnet-v2-cm>




== DS-CNN 深度可分离卷积神经网络

=== 模型设计
为了进一步降低模型的参数量，减少内存开销并提高运算速度，在前述基础CNN模型和ResNet模型的基础上，设计DS-CNN深度可分离卷积神经网络。基础的CNN网络中，每个 $K times K$ 的标准卷积核都要横跨全部 $C_"in"$ 个输入通道，同时完成“空间滤波”与“跨通道融合”，生成 $C_"out"$ 个输出通道所需的参数量为 $K^2 C_"in" C_"out"$。相比之下，深度可分离卷积将该过程分解为两步：首先利用逐通道深度卷积（Depthwise Conv，分组数 `groups` $= C_"in"$），为每个输入通道仅分配 1 个 $K times K$ 卷积核独立提取空间特征，参数量为 $K^2 C_"in"$；随后利用 $1 times 1$ 逐点卷积（Pointwise Conv）对各通道特征进行线性组合，输出 $C_"out"$ 个通道，参数量为 $C_"in" C_"out"$。两者的参数量比值为：

$ P_"dsc" / P_"std" = (K^2 C_"in" + C_"in" C_"out") / (K^2 C_"in" C_"out") = 1 / C_"out" + 1 / K^2 $

当采用 $3 times 3$ 卷积核（$K = 3$）且输出通道数较大时，DS-CNN 的参数量与乘加计算量可降至标准卷积的约 $1/9 \~ 1/8$。例如在 `64 → 128` 通道层中，参数量由 `73,728` 降至 `8,768`，降幅约 88.1%。与此同时，DS-CNN 仍能保持良好的识别精度，原因在于：一方面，手写汉字图像具有较强的局部空间相关性，逐通道独立的 `3 × 3` 卷积已足以有效捕捉横、竖、撇、捺等局部笔画边缘。另一方面，紧随其后的 `1 × 1` 逐点卷积依然保留了完整的跨通道信息融合能力，且深度卷积与逐点卷积之间加入的 `BatchNorm2d + ReLU` 进一步增强了非线性表达。此外，在数千量级样本的训练集上，大幅削减冗余卷积参数也有助于抑制过拟合。

采用混合式深度可分离卷积网络（`DS-CNN`）。该网络沿用与 `BasicCNN` 完全一致的 `(1, 64, 64)` 输入尺度、`32 → 64 → 128` 通道扩展、`64×64 → 8×8` 下采样路径以及分类头（`AdaptiveAvgPool2d(1×1)` + `Dropout(0.2)` + `Linear(128, 20)`）。在每个特征块（`DSBlock 0 ~ 2`）内部，第一层保留标准 `3 × 3` 卷积（`+ BN + ReLU`）以保证 `1→32`、`32→64`、`64→128` 升维阶段的充分空间与跨通道耦合，第二层则替换为深度可分离卷积（`DW 3×3 + PW 1×1 + BN + ReLU`）完成轻量特征提炼，最后接 `2 × 2` 最大池化。相比全标准卷积的 `BasicCNN`（289,460 参数），该模型将总参数量压缩至 119,444（降幅约 58.7%），在轻量化与特征表达能力之间取得了良好平衡。

#figure(
  image("figures/dscnn_pointnet_style.svg", width: 100%),
  caption: [DS-CNN 结构示意图],
) <fig:dscnn-arch>

#figure(
  table(
    columns: (0.9fr, 1.1fr, 2.3fr, 1.3fr),
    align: center,
    stroke: none,
    inset: (x: 4pt, y: 5pt),
    table.hline(stroke: 0.8pt),
    table.header([阶段], [模块名称], [核心操作], [输出张量形状（C×H×W）]),
    table.hline(stroke: 0.5pt),
    [输入], [Input], [归一化单通道灰度图], [`1 × 64 × 64`],
    [特征提取], [`DSBlock 0`], [`Conv 3×3` + `DW 3×3 + PW 1×1` + `MaxPool 2×2`], [`32 × 32 × 32`],
    [特征提取], [`DSBlock 1`], [`Conv 3×3` + `DW 3×3 + PW 1×1` + `MaxPool 2×2`], [`64 × 16 × 16`],
    [特征提取], [`DSBlock 2`], [`Conv 3×3` + `DW 3×3 + PW 1×1` + `MaxPool 2×2`], [`128 × 8 × 8`],
    [分类头], [全局池化与展平], [`AdaptiveAvgPool2d(1×1)` + `Flatten`], [`128`],
    [分类头], [线性分类层], [`Dropout(0.2)` + `Linear(128 → 20)`], [`20`],
    table.hline(stroke: 0.8pt),
  ),
  caption: [DS-CNN 逐层结构与输出维度],
) <tab:dscnn-layers>

=== 实验参数设置
保持和前述模型一致的超参数设置。

=== 实验结果与性能分析

1. *训练收敛过程与计算开销*

使用公开训练集对DS-CNN模型进行训练。模型在 50 个 epoch 内平稳收敛，借助每块首层标准 `3 × 3` 卷积对底层笔画与通道耦合的支撑，验证错误率持续平滑下降，未出现剧烈抖动，并在第 47 轮（`Epoch 47`）取得最佳验证准确率 *96.65%*（验证损失 0.1377）。50 轮纯训练总耗时 235.18 s，平均每轮约 4.70 s。

#figure(
  image("figures/dscnn_v2_error.png", width: 82%),
  caption: [DS-CNN 训练与验证分类错误率变化曲线],
) <fig:dscnn-error>

2. *测试集整体指标与轻量化权衡*

在公开测试集合手写验证集/测试集上对模型性能进行评估。可以看到，尽管 `DS-CNN` 的参数量仅为 *119,444*，它在公开测试集上依然取得了 *95.22%* 的 Top-1 准确率（1,136/1,193）与 *95.21%* 的 Macro F1，且在手写验证集与手写测试集上分别达到了 *97.50%*（195/200）与 *99.50%*（199/200），跨书写者泛化表现与 `BasicCNN` 和 `SmallResNetV2` 几乎持平。

在 GPU 上测量 `batch_size = 1` 的单字推理延迟时，`DS-CNN`（均值 2.730 ms、中位数 2.179 ms）反而略高于 `BasicCNN`（0.889 ms），这是因为在输入分辨率较小（`64 × 64`）且单样本批大小为 1 时，深度可分离卷积拆分成多层小核与逐点卷积后增加了 CUDA 内核调度与内存访存次数，算子启动开销大于计算量节省带来的收益。但在参数量与模型存储占用方面，`DS-CNN` 展现出显著的轻量化优势。

#figure(
  {
    set text(size: 10pt)
    table(
      columns: (1.5fr, 1.3fr, 1.5fr, 1.3fr),
      align: center,
      stroke: none,
      inset: (x: 4pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header([评估指标], [实测结果], [效率指标], [实测结果]),
      table.hline(stroke: 0.5pt),
      [公开测试集 Top-1 准确率], [`95.22%`（1136/1193）], [模型参数量], [`119,444`],
      [Macro Precision / Recall], [`95.26%` / `95.22%`], [平均每轮训练时间], [`4.70 s/epoch`],
      [Macro F1 / Test Loss], [`95.21%` / `0.1655`], [最佳验证轮次], [`Epoch 47`（`96.65%`）],
      [自写验证 / 测试集 Top-1], [`97.50%` / `99.50%`], [单字推理延迟（均值/中位）], [`2.730 ms` / `2.179 ms`],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [DS-CNN 综合性能与计算开销汇总],
) <tab:dscnn-metrics>

3. *混淆矩阵与类别错误分析*
模型在公开测试集上共出现 57 例误判，整体表现均衡，高频混淆依然集中在少数结构高度相近的字对上：包括“土 ↔ 士”（14 例，双向各 7 例）、“日 ↔ 田”（4 例）、“日 ↔ 目”（4 例）以及“木 ↔ 本”（4 例）。相比参数量更大的标准卷积和残差网络，`DS-CNN` 以不到一半的参数量维持了 95.22% 的公开测试精度与 99.50% 的自写测试精度，体现出轻量化结构在精度与参数压缩之间的良好权衡。

#figure(
  grid(
    columns: 2,
    gutter: 0.8em,
    image("figures/dscnn_v2_confusion_matrix.png", width: 100%),
    image("figures/dscnn_v2_per_class_accuracy.png", width: 100%),
  ),
  caption: [DS-CNN 公开测试集混淆矩阵（左）与各类别准确率（右）],
) <fig:dscnn-cm>

== 三种模型的对比分析


#figure(
  {
    set text(size: 9.5pt)
    table(
      columns: (1.6fr, 1.1fr, 1.2fr, 1.1fr),
      align: center,
      stroke: none,
      inset: (x: 4pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header([对比指标], [`BasicCNN`], [`SmallResNetV2`], [`DS-CNN`]),
      table.hline(stroke: 0.5pt),
      [核心卷积模块], [双层 `3×3` 标准卷积], [残差块（`AvgPool` 捷径）], [`Conv 3×3` + `DW/PW` 可分离卷积],
      [模型参数量], [`289,460`], [`698,420`], [*`119,444`*],
      [最佳验证轮次（验证准确率）], [Epoch 41（`97.49%`）], [*Epoch 27（`97.35%`）*], [Epoch 47（`96.65%`）],
      [平均每轮训练时间], [*`3.64 s/epoch`*], [`3.78 s/epoch`], [`4.70 s/epoch`],
      [单字推理延迟（均值 / 中位）], [*`0.889 ms` / `0.816 ms`*], [`2.165 ms` / `1.982 ms`], [`2.730 ms` / `2.179 ms`],
      [公开测试集 Top-1], [`96.23%`], [*`96.31%`*], [`95.22%`],
      [公开测试集 Macro F1], [`96.22%`], [*`96.31%`*], [`95.21%`],
      [自写验证集 Top-1（200 字）], [*`98.50%`*], [`97.50%`], [`97.50%`],
      [自写测试集 Top-1（200 字）], [*`100.00%`*], [`99.50%`], [`99.50%`],
      [“土 ↔ 士”混淆错例数], [`15`], [*`10`*], [`14`],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [三种 CNN 识别器性能与开销汇总对比],
) <tab:three-models-compare>

1. *识别精度与形近字区分*

在公开测试集上，`SmallResNetV2`（96.31%）与 `BasicCNN`（96.23%）几乎持平，两者仅相差 0.08 个百分点，均高于 `DS-CNN`（95.22%）。在自写测试集上，三者均取得了较高的正确率。从形近字角度看，`SmallResNetV2` 的“土 ↔ 士”混淆最少（10 例，`BasicCNN` 为 15 例，`DS-CNN` 为 14 例），这得益于其 `AvgPool` 捷径保留了细窄笔画，使浅层笔画比例信息得以在深层复用。

2. *参数量与推理效率*

参数量方面，`DS-CNN`（119,444）< `BasicCNN`（289,460）< `SmallResNetV2`（698,420）。`DS-CNN` 比 `BasicCNN` 少 58.7% 的参数，而公开测试集精度仅下降约 1 个百分点，在存储与内存受限的场景下性价比最高。但在单字推理延迟上，`BasicCNN`（0.889 ms）最快，`SmallResNetV2`（2.165 ms）次之，`DS-CNN`（2.730 ms）反而最慢。这是因为在 `batch_size = 1`、输入仅为 `64 × 64` 的条件下，GPU 上的耗时主要由算子启动与访存开销决定，而非计算量。深度可分离卷积把一次标准卷积拆成多个小算子，残差结构又额外引入了捷径分支，二者都增加了算子数量，而 `BasicCNN` 结构最规整、算子最少。

3. *训练难度与收敛特性*

`SmallResNetV2` 收敛最快，在第 27 轮即达到最佳验证准确率，残差通路使梯度传播更顺畅；`BasicCNN` 居中（第 41 轮）；`DS-CNN` 最慢（第 47 轮，平均每轮 4.70 s），原因是逐通道深度卷积的表达能力较弱，需要更多轮次来拟合通道间的融合权重。

== 归一化方法对批大小的敏感性分析

为检验不同归一化方法对Batch Size变化的敏感程度，本节固定结构最简洁且性能均衡的 `BasicCNN` 主干（总参数量 289,460），仅将卷积层后的归一化模块分别设置为批归一化（`BatchNorm2d`）与层归一化（`LayerNorm`）。在保持数据集划分、输入尺寸 `(1, 64, 64)`、训练预算（50 epochs）、`AdamW`（`lr = 1e-3 → 1e-5`）与 `CosineAnnealingLR` 完全一致的前提下，分别测试 `batch_size = 8 / 32 / 128` 三档批大小，共完成 6 组对照实验。

从计算机制上看，`BatchNorm` 沿 `(N, H, W)` 维度在当前批次的所有样本间统计每个通道的均值与方差，因此批统计量的估计精度直接受 `batch_size` 影响；而 `LayerNorm` 沿 `(C, H, W)` 维度仅在单张样本内部计算统计量，理论上与批大小无关。

#figure(
  {
    set text(size: 9.5pt)
    table(
      columns: (1.0fr, 0.8fr, 0.9fr, 1.0fr, 1.0fr, 0.9fr, 0.9fr),
      align: center,
      stroke: none,
      inset: (x: 4pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([归一化方式], [Batch Size], [最佳轮次], [最佳验证准确率], [公开测试集 Top-1], [Test Loss], [每轮耗时]),
      table.hline(stroke: 0.5pt),
      [`BatchNorm`], [`8`], [Epoch 33], [*`97.77%`*], [*`96.40%`*], [*`0.1260`*], [`4.88 s`],
      [`BatchNorm`], [`32`], [Epoch 32], [`97.35%`], [`96.31%`], [`0.1440`], [`4.33 s`],
      [`BatchNorm`], [`128`], [Epoch 43], [`97.07%`], [`95.81%`], [`0.1412`], [`3.28 s`],
      table.hline(stroke: 0.5pt),
      [`LayerNorm`], [`8`], [Epoch 50], [`96.09%`], [`95.14%`], [`0.1637`], [`5.30 s`],
      [`LayerNorm`], [`32`], [Epoch 48], [`94.56%`], [`93.63%`], [`0.2047`], [`4.14 s`],
      [`LayerNorm`], [`128`], [Epoch 49], [`92.33%`], [`89.35%`], [`0.3705`], [`3.31 s`],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [BatchNorm 与 LayerNorm 在不同 Batch Size 下的性能对比],
) <tab:norm-ablation>

#figure(
  image("figures/norm_ablation_curves.png", width: 96%),
  caption: [BatchNorm 与 LayerNorm 在不同批大小下的验证集错误率收敛曲线],
) <fig:norm-curves>

#figure(
  image("figures/norm_ablation_sensitivity.png", width: 72%),
  caption: [两种归一化方法测试集准确率随 Batch Size 的变化对比],
) <fig:norm-sensitivity>

结合图表数据，可以得出以下三点结论：

1. *小批条件下 `BatchNorm` 前期震荡剧烈，`LayerNorm` 曲线更平滑*：在 `batch_size = 8` 时，`BatchNorm` 在训练前期（第 4、8、15 轮）出现了高达 54.7% 的验证错误率尖峰，原因是单批样本数过少导致批内均值与方差估计噪声较大；随着批大小增至 `32` 和 `128`，`BatchNorm` 前期尖峰显著减弱并迅速收敛。相比之下，`LayerNorm` 在单样本内部完成归一化，不依赖批内统计量，因此在三档批大小下曲线均保持平滑、未出现异常抖动。
2. *固定训练轮次下 `BatchNorm` 整体精度更高，`LayerNorm` 对更新步数更敏感*：在 `8 / 32 / 128` 三档批大小下，`BatchNorm` 均保持在 `95.81% ~ 96.40%` 的高准确率区间（`bs = 8` 虽前期震荡，但在 50 轮余弦退火后期仍借助滑动统计量收敛至 96.40%）。而 `LayerNorm` 测试准确率随批大小增大出现明显下降（`95.14% → 93.63% → 89.35%`），原因主要有两个方面：其一，`LayerNorm` 对全部通道联合归一化会削弱卷积通道间原有的相对尺度差异，导致其在卷积视觉任务上的收敛速度慢于 `BatchNorm`（三组最佳轮次均落在第 48 \~ 50 轮）；其二，在总轮数固定为 50 的预算下，`bs = 8` 每轮可执行 510 次梯度更新，而 `bs = 128` 每轮仅更新 32 次，使得 `LayerNorm` 在大 batch 下总优化步数不足、尚未充分收敛。

= 整页手写汉字检测与识别系统

== 字块检测器与系统框架

为实现完整的汉字分割检测功能，本实验设计了一套不依赖预设行列数的通用投影字块检测器，并将其与前文训练好的三种 CNN 识别器串联，整体流程如下：

1. *前景提取与边缘去噪*：将整页扫描图像转为灰度图后，以固定阈值 `gray < 180` 提取墨迹前景掩码，并屏蔽图像四周 `20 px` 范围内的扫描黑边阴影。
2. *水平投影切行与粘连分裂*：对前景掩码按行求和得到水平投影，桥接小于 `14 px` 的字内竖向间隙。若因上下行笔画轻度粘连导致行高超过中位行高的 `1.65` 倍，则在行带中间的投影谷底处迭代切分，恢复独立文本行。
3. *垂直投影切字与候选框收紧*：在每个文本行内统计垂直投影，桥接小于 `11 px` 的字内左右间隙（保持“人”“入”“木”等左右分离笔画的完整性），过滤少于 `15` 个墨迹像素的噪点后，按实际墨迹边界收紧生成候选边界框 `[x1, y1, x2, y2]`。
4. *统一候选框裁剪与 CNN 识别*：将同一套检测候选框裁剪（四周外扩 `2 px`）并经 `Letterbox(64)` 与 `Normalize(mean = 0.5, std = 0.5)` 标准化为 `(1, 64, 64)` 张量，分别送入 `BasicCNN`、`SmallResNetV2` 与 `DS-CNN` 进行前向推理，最终在原图每个检测框上方标注识别出的汉字类别。

== 检测与端到端识别结果

将自动检测出的候选框与自写验证页（200 字）、自写测试页（200 字）的人工标注真值框按 `IoU ≥ 0.5` 进行一对一贪心匹配，统计检测精确率（Precision）、召回率（Recall）、平均 IoU，以及三种 CNN 在检出匹配框上的分类准确率与全页端到端识别召回率，结果汇总于 @tab:page-eval。

#figure(
  {
    set text(size: 9.2pt)
    table(
      columns: (0.8fr, 1.1fr, 0.9fr, 1.0fr, 1.0fr, 1.1fr, 1.0fr),
      align: center,
      stroke: none,
      inset: (x: 3.5pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([数据页], [识别模型], [TP / FP / FN], [检测 Precision], [检测 Recall], [检出框分类准确率], [端到端召回率]),
      table.hline(stroke: 0.5pt),
      [验证页], [`BasicCNN`], [`195 / 3 / 5`], [`98.48%`], [`97.50%`], [*`98.46%`*（192/195）], [*`96.00%`*],
      [验证页], [`SmallResNetV2`], [`195 / 3 / 5`], [`98.48%`], [`97.50%`], [`97.44%`（190/195）], [`95.00%`],
      [验证页], [`DS-CNN`], [`195 / 3 / 5`], [`98.48%`], [`97.50%`], [`96.92%`（189/195）], [`94.50%`],
      table.hline(stroke: 0.5pt),
      [测试页], [`BasicCNN`], [`198 / 1 / 2`], [*`99.50%`*], [*`99.00%`*], [*`100.00%`*（198/198）], [*`99.00%`*],
      [测试页], [`SmallResNetV2`], [`198 / 1 / 2`], [*`99.50%`*], [*`99.00%`*], [`99.49%`（197/198）], [`98.50%`],
      [测试页], [`DS-CNN`], [`198 / 1 / 2`], [*`99.50%`*], [*`99.00%`*], [`99.49%`（197/198）], [`98.50%`],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [整页手写汉字检测（`IoU ≥ 0.5`）与端到端识别评估结果],
) <tab:page-eval>

由 @tab:page-eval 可知，通用投影检测器在自写验证页上取得了 `98.48%` 的精确率与 `97.50%` 的召回率（平均 IoU 为 `0.9972`）；在自写测试页上取得了 *99.50%* 的精确率与 *99.00%* 的召回率（平均 IoU 为 `1.0000`）。在相同的检测候选框下，三种识别器均表现出优秀的端到端识别能力，其中 `BasicCNN` 在测试页 198 个正确检出的字块上取得了 *100.00%* 的分类准确率（全页端到端召回率 *99.00%*），`SmallResNetV2` 与 `DS-CNN` 亦达到 *99.49%*（端到端召回率 *98.50%*）。

== 整页效果展示与案例分析

@fig:page-e2e 并列展示了 `BasicCNN` 在自写验证页与测试页上的端到端框旁标注结果（绿色框表示检测且识别正确，红色框表示检测正确但类别误判，橙色框表示检测异常合并框）。

#figure(
  grid(
    columns: 2,
    gutter: 0.8em,
    image("figures/val_BasicCNN_annotated.png", width: 100%),
    image("figures/test_BasicCNN_annotated.png", width: 100%),
  ),
  caption: [整页手写汉字端到端检测与框旁标注效果（左：验证页；右：测试页）],
) <fig:page-e2e>

结合可视化结果对典型成功与失败案例分析如下：

1. *成功案例*：对于书写间距清晰、无跨字粘连的绝大多数字符（如测试页第 1 \~ 6 行与第 8 \~ 10 行全部字符），检测器生成的边界框紧贴墨迹外缘，配合 `Letterbox` 等比缩放后送入分类器，能够稳定识别“一/二/三”“土/士”“日/目”等各类手写汉字，测试页正确检出的 198 个字块实现了零分类错误。
2. *失败案例*：端到端系统的少数失分主要来自两类原因。其一是*横向间距过近导致的字块合并*：如测试页第 7 行中的“人”与“天”因捺尾与撇头水平间距小于 `11 px`，被垂直投影桥接规则合并为单个橙色宽框（造成 `FP = 1, FN = 2`），裁剪后被识别器误判为“本”；验证页中亦出现了 3 处类似的相邻字合并。其二是*单字形近字误判*：如验证页第 7、8、10 行中的 3 个“大”字在检测正确的前提下被 `BasicCNN` 误判为“天”。这表明基于投影间距阈值的传统检测器在“防止拆碎分离笔画”与“防止合并紧密邻字”之间存在固有权衡，后续可结合字符纵横比先验或连通域分析进一步优化。

= 实验中遇到的问题与解决过程

1. *初版 ResNet 中期验证剧烈抖动且精度低于基线*
   - *异常现象*：`SmallResNet` 在第 11、14 与 27 轮验证准确率骤降至 `22.59%`、`27.75%` 与 `43.38%`，公开测试集 Top-1 仅为 `95.73%`，略低于 `BasicCNN`（`96.23%`）。
   - *原因排查*：下采样捷径中的 `1×1` 卷积（`stride = 2`）隔行隔列跳采易漏掉细窄笔画，且每阶段仅 1 个残差块尚未充分发挥深层精炼优势。
   - *解决方法与效果*：在 `SmallResNetV2` 中将捷径改为 `AvgPool2d(2×2) + 1×1 Conv (stride = 1)` 并将每阶段扩展为 2 个残差块后，彻底消除了中期验证暴跌，第 27 轮即提前收敛至 `97.35%`，公开测试集 Top-1 提升至 *96.31%*，“土 ↔ 士”错例降至 10 例。

2. *`2×2` 空间池化导致跨书写者泛化大幅下降*
   - *异常现象*：尝试将 `SmallResNet` 末端 `1×1 GAP` 改为 `2×2` 空间池化以保留象限位置时，验证准确率虽达 `97.35%`，但公开测试集跌至 `94.64%`，自写测试集更从 `99.50%` 跌至 `85.50%`。
   - *原因排查*：`2×2` 池化使线性层输入维度扩大 4 倍并强绑定了字符在画布中的绝对象限位置，导致模型过拟合于公开训练集的居中比例习惯。
   - *解决方法与效果*：回退并坚持采用 `1×1` 全局平均池化（`GAP`），保住了跨书写者的空间平移与尺度不变性，使自写测试集准确率稳定在 *99.50% \~ 100.00%*。

3. *CUDA 确定性算法模式下 `AdaptiveAvgPool2d(2, 2)` 反向传播报错*
   - *异常现象*：在开启 `torch.use_deterministic_algorithms(True)` 保证实验可复现时，运行 `SmallResNetPool2x2` 触发 `RuntimeError: adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation`。
   - *解决方法与效果*：由于输入该池化层的特征图尺寸固定为 `8 × 8`，将其替换为在 `8 × 8` 上数学完全等价且具备确定性 CUDA 反向实现的 `nn.AvgPool2d(kernel_size = 4, stride = 4)`，顺利完成全部 50 轮可复现训练。

4. *整页字块切分时上下行笔画粘连导致大量漏检*
   - *异常现象*：初版投影检测器在自写验证页上仅检出 146 个候选框，检测召回率仅为 `58.00%`（`Precision = 79.45%`）。
   - *原因排查*：验证页第 6 \~ 9 行存在个别字竖笔跨行轻微重叠，使水平投影在行间未降为 0，单次分裂无法拆开连续合并的多行文本带。
   - *解决方法与效果*：引入基于中位行高（`> 1.65 × med_h`）的迭代投影谷底分裂机制后，验证页检测召回率由 `58.00%` 大幅提升至 *97.50%*（精确率 *98.48%*，平均 IoU 达 `0.9972`）。

= 实验结论

本实验围绕手写汉字识别任务完成了从数据集构建、多架构 CNN 对比、归一化敏感性消融、底层算子与传统特征对照到整页端到端检测识别系统的完整实践，呼应第 1 章的四个研究目标，得出以下结论：

1. *20 类手写汉字单字识别性能*：基于 `CASIA-HWDB1.1` 按书写者互不重叠划分构建的 20 类数据集配合 `Letterbox` 与 `RandomAffine` 增强，使三种 CNN 模型在公开测试集上均取得了 `95.22% ~ 96.31%` 的高准确率，在自写测试集上均达到 `99.50% ~ 100.00%`，验证了卷积神经网络在脱机手写汉字分类上的良好泛化能力。
2. *不同 CNN 结构的精度-效率权衡*：`SmallResNetV2`（698,420 参数）在公开测试集精度（*96.31%*）、训练收敛速度（Epoch 27）和“土 ↔ 士”形近字区分（仅 10 例错例）上综合最优；`BasicCNN`（289,460 参数）结构最规整，在 `batch_size = 1` 的 GPU 单字推理下延迟最低（*0.889 ms*），且精度（96.23%）几乎持平；`DS-CNN`（119,444 参数）以不到 `BasicCNN` 一半的参数量维持了 `95.22%` 的公开测试精度，在存储受限场景具备明显优势（但在极小批单字 GPU 推理下因算子拆分导致调度开销略高）。此外，与手工 `HOG + MLP`（`89.19%`）及纯 NumPy 手写算子（梯度误差 `< 1e-14`）的对照进一步证明了端到端卷积特征在应对书写形变上的优越性。
3. *归一化方法对 Batch Size 的敏感性*：固定 `BasicCNN` 测试 `batch_size = 8 / 32 / 128` 表明，`BatchNorm` 在极小批（`bs = 8`）初期会出现高达 54.7% 错误率的统计量震荡，但在 50 轮训练后仍保持 `95.81% ~ 96.40%` 的高精度；`LayerNorm` 全程曲线平滑无尖峰，但收敛较慢且在固定轮数下对大 batch 更新步数减少更敏感（`bs = 128` 时降至 `89.35%`）。因此，中大批量下优先选用 `BatchNorm`，极小批量防震荡时可选用 `LayerNorm` 并适当增加训练轮次。
4. *整页检测与识别系统及改进方向*：通用投影检测器在 `IoU ≥ 0.5` 下于验证页与测试页分别取得了 `98.48% / 97.50%` 与 `99.50% / 99.00%` 的精确率/召回率，串联 `BasicCNN` 在测试页达到 *99.00%* 的全页端到端召回率。当前系统的主要局限在于“人+天”等横向紧邻字块合并以及“土/士”“日/目”等形近字混淆，后续可通过引入字符宽高比约束、连通域二次切分以及注意力机制或难例微调进一步提升端到端鲁棒性。

= 附录：复现材料与代码说明

== 提交目录与代码文件结构

本实验的全部源码、数据集划分清单、训练权重、评估结果与报告排版文件均按以下目录结构组织于 `experiment1/` 下：

```text
experiment1/
├── code/                               # 实验源码目录（共 11 个脚本）
│   ├── data_processor.py               # 解析 CASIA-HWDB1.1 .gnt 文件并筛选 20 类单字
│   ├── train_cnn.py                    # BasicCNN 训练/评估/特征图可视化与共享数据管线
│   ├── train_resnet.py                 # 初版 SmallResNet 训练与评估
│   ├── train_resnet2.py                # 改进版 SmallResNetV2（AvgPool 捷径 + 双残差块）
│   ├── train_resnet3.py                # 空间池化对照 SmallResNetPool2x2
│   ├── train_dscnn.py                  # 纯深度可分离卷积 DS-CNN（v1）及多划分评估
│   ├── train_dscnn_v2.py               # 混合深度可分离卷积 DS-CNN（主方案）
│   ├── train_norm_ablation.py          # BatchNorm vs LayerNorm 对 Batch Size 敏感性实验
│   ├── page_detect_eval.py             # 整页投影字块检测（IoU ≥ 0.5）与端到端识别评估
│   ├── train_cnn_hand.py               # 纯 NumPy 手写 CNN 前向/反向算子与梯度核对（加分项 a）
│   └── train_hog_mlp.py                # 纯手工 HOG 特征 + MLP 对照方案（加分项 b）
├── dataset/
│   ├── CASIA-HWDB1.1/                  # 原始 .gnt 数据集（train / test）
│   ├── processed_dataset/              # 筛选导出的 20 类 PNG 单字图
│   └── handwritten/                    # 自写手写页（page_1_val.jpg, page_2_test.jpg）、
│                                       # val/test 裁剪图及 val_annotations.json / test_annotations.json
├── models/                             # 各实验保存的最优权重（best_model_*.pth）
├── result/                             # 支撑实验结果、指标（JSON/CSV）与可视化图表
│   ├── dataset/                        # 按书写者互不重叠划分（train/val/test 及 splits.json）
│   ├── CNN_BASIC_20261201_195831/      # BasicCNN 结果与特征图
│   ├── RESNET_SMALL_20261205_173116/   # 初版 SmallResNet 结果
│   ├── RESNET_V2_20261205_174434/      # 改进版 SmallResNetV2 结果
│   ├── RESNET_POOL2X2_20261205_181424/ # 2×2 空间池化对照结果
│   ├── DSCNN_20261206_162414_305111/   # 纯深度可分离对照结果
│   ├── DSCNN_V2_20261206_163455_239438/# 混合深度可分离 DS-CNN 结果
│   ├── NORM_ABLATION/                  # BN vs LN 6 组批大小敏感性实验结果与图表
│   ├── PAGE_EVAL/                      # 整页检测 IoU ≥ 0.5 与端到端框旁标注结果
│   ├── MANUAL_CNN/                     # 手写算子梯度核对报告（grad_check.json）
│   └── HOG_MLP/                        # HOG + MLP 速度、准确率与错例汇总
└── report/
    ├── 课程实验报告.typ                 # Typst 实验报告源码
    └── figures/                        # 报告引用的全部矢量结构图与实验曲线图
```

== 环境依赖与代码复现说明

1. *环境依赖*
   - 操作系统与硬件：Windows 11，NVIDIA GeForce RTX 4060 Laptop GPU（16 CPU 线程）。
   - Python 环境：Python `3.13.5`，主要依赖库包括 `torch`（`2.14.1+cu130` / `2.15.0+cu132`）、`torchvision`、`numpy`、`pillow`、`matplotlib`、`scikit-learn`；报告编译工具为 `typst`。

2. *一键复现命令（在 `experiment1/code` 目录下执行）*

```powershell
# 1) 解析原始 .gnt 数据并按书写者划分 train / val / test
python data_processor.py
python train_cnn.py --mode prepare

# 2) 训练并评估三种 CNN 主模型及结构消融变体（均为 50 epochs, seed = 42）
python train_cnn.py --mode train
python train_cnn.py --mode feature_maps --run-name CNN_BASIC_20261201_195831
python train_resnet.py --mode train
python train_resnet2.py --mode train
python train_resnet3.py --mode train
python train_dscnn.py --mode train
python train_dscnn_v2.py --mode train

# 3) BatchNorm vs LayerNorm 对批大小的敏感性消融（bs = 8, 32, 128）
python train_norm_ablation.py --batch-sizes 8 32 128 --norms bn ln --epochs 50

# 4) 整页手写汉字自动检测（IoU >= 0.5）与三种 CNN 端到端识别评估
python page_detect_eval.py

# 5) 选做加分项：手写 NumPy 算子梯度核对与纯手工 HOG + MLP 对照
python train_cnn_hand.py --mode verify
python train_hog_mlp.py --epochs 50
```

