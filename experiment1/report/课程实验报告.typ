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
#pagebreak()
#outline(
  title: align(center, text(font: "SimHei", size: 16pt, weight: "regular")[目　录]),
  indent: 1.5em,
  depth: 3,
)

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

按上述实验参数设置，在CASIA-HWDB1.1数据集的20个字类上进行训练，共完成 50 个 epoch 的迭代优化与评估，现从训练收敛过程、测试集精度与推理效率、特征图演化及典型错误四个方面对基础CNN卷积神经网络的性能进行分析。

1. *训练收敛过程与时间开销*

在前 10 个 epoch 内模型快速收敛，第 10 轮时验证集准确率已达到 92.33%。在中期阶段由于学习率仍处于较高区间，验证集出现过若干次明显抖动。随后随着 `CosineAnnealingLR` 将学习率逐步退火至 `3e-4` 以下，第 35 轮起验证曲线明显平稳。最优权重出现在第 41 轮，此时验证准确率达到最高值 *97.49%*，训练集准确率为 98.68%。至第 50 轮时训练与验证准确率分别为 98.80% 与 97.35%，两者差距仅约 1.45%，未出现严重过拟合。时间开销方面，50 轮纯训练总耗时 182.19 s，训练与验证总耗时 206.93 s。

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

为直观观察网络内部的特征提取过程，@fig:basic-cnn-fmaps 展示了“一、中、本、土” 4 个测试样本在各 `ConvBlock` 阶段响应最强的特征图通道。可以看到，浅层 `ConvBlock 0`（`32×32`）清晰保留了汉字的笔画边缘与骨架轮廓。中层 `ConvBlock 1`（`16×16`）开始分离出横、竖及交叉等局部部件响应。深层 `ConvBlock 2`（`8×8`）则进一步抽象为低分辨率的高层语义热区，逐步完成由局部笔画到类别判别的过渡。

#figure(
  image("figures/basic_cnn_feature_maps.png", width: 92%),
  caption: [BasicCNN 各卷积块高响应特征图可视化示例],
) <fig:basic-cnn-fmaps>

进一步结合公开测试集的混淆矩阵与各类别准确率可知，“三”（60/60）与“天”（59/59）达到 100% 准确率，其余 14 个汉字位于 96.6% \~ 98.3% 之间。识别短板主要集中在少数结构高度相似的形近字上，其中“土”准确率最低（81.36%，48/59），误判的 11 个样本全部被预测为“士”，其次为“日”（88.33%，5 个误判为“目”）与“士”（93.33%，4 个误判为“土”）。在全部 45 个测试错误中，“土 ↔ 士”双向混淆共占 15 例（33.3%），“日 ↔ 目”占 6 例，“人 ↔ 入”与“木 ↔ 本”各占 3 例。这主要是因为“土”与“士”仅在上下两横的长度比例上存在细微差异，而 `BasicCNN` 末端采用 `AdaptiveAvgPool2d(1, 1)` 将 `8×8` 特征图直接全局平均，弱化了空间位置与笔画比例信息，从而限制了对该类细粒度形近字的区分能力。

#figure(
  grid(
    columns: 2,
    gutter: 0.8em,
    image("figures/basic_cnn_confusion_matrix.png", width: 100%),
    image("figures/basic_cnn_per_class_accuracy.png", width: 100%),
  ),
  caption: [BasicCNN 测试集混淆矩阵与各类别准确率],
) <fig:basic-cnn-cm>

== ResNet 残差网络

=== 模型设计

基础CNN卷积神经网络虽然取得了 96.23% 的测试集准确率，但在“土/士”“日/目”等细粒度形近字上仍存在较多混淆。其原因之一在于纯顺序堆叠的卷积与池化层在逐级抽象过程中容易衰减浅层的笔画边缘与比例信息。为此，本节构建了一个参数量相近的小型残差网络，通过引入跨层跳跃连接（Shortcut Connection）实现浅层笔画特征与深层语义特征的直接复用。

为严格控制对比变量，采用与基础CNN卷积神经网络完全一致的输入尺度 `(1, 64, 64)`、通道递增（`32 → 64 → 128`）、空间下采样（`64×64 → 32×32 → 16×16 → 8×8`）以及分类头结构（`AdaptiveAvgPool2d(1×1)` + `Dropout(0.2)` + `Linear(128, 20)`），总参数量为 310,452。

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

模型在第 5 轮即迅速将验证准确率提升至 91.49%，但在训练中期验证集准确率出现了剧烈抖动，验证准确率一度分别回落至 22.59%、27.75% 与 43.38%。这主要是因为初期较高的学习率（`1e-3`）配合双分支 `BatchNorm` 统计量更新容易在个别批次发生偏移。直到第 28 轮后随着学习率余弦退火下降，验证曲线才逐渐趋于平稳。最优权重出现在第 37 轮，此时验证准确率为 97.21%，50 轮纯训练总耗时 202.37 s，训练与验证总耗时 229.92 s。

#figure(
  image("figures/resnet_small_error.png", width: 82%),
  caption: [SmallResNet 训练与验证分类错误率变化曲线],
) <fig:resnet-small-error>

2. *测试集整体指标与效率对比*

在公开测试集与手写验证/测试集上对最优权重进行评估。`SmallResNet` 在公开测试集上正确识别 1,142 张、误判 51 张，取得 *95.73%* 的 Top-1 准确率与 *95.71%* 的 Macro F1。在自写验证集与自写测试集上分别取得 *98.00%*（196/200）与 *99.50%*（199/200）的准确率。在同设备下测量 `batch_size = 1` 的单字纯前向推理延迟，平均耗时为 *2.165 \~ 3.267 ms*，受限于额外的跳跃分支算子开销，推理速度较 `BasicCNN`有所增加。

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

由公开测试集混淆矩阵与各类别准确率可知，相比 `BasicCNN`，`SmallResNet` 将“土”的类别准确率从 81.36% 提升至 *86.44%*（`土 → 士` 错例由 11 例降至 7 例），但“士”（90.00%）和“日”（85.00%）略有回落，总体准确率（95.73%）略低于 `BasicCNN`（96.23%）。在全部 51 个公开测试错误中，高频混淆对主要为“土 ↔ 士”（12 例）、“日 ↔ 目”（5 例）、“日 ↔ 田”（4 例）、“人 ↔ 入”（3 例）与“木 ↔ 本”（3 例）。

#figure(
  grid(
    columns: 2,
    gutter: 0.8em,
    image("figures/resnet_small_confusion_matrix.png", width: 100%),
    image("figures/resnet_small_per_class_accuracy.png", width: 100%),
  ),
  caption: [SmallResNet 公开测试集混淆矩阵（左）与各类别准确率（右）],
) <fig:resnet-small-cm>

@fig:resnet-small-cases 抽取了 6 个典型误判样本。可以观察到，当书写存在连笔或笔画长度比例接近时（如第 1 例“土”上横偏长、第 5 例“士”上下横近乎等长），模型极易在“土/士”之间摇摆；第 2、3 例“日”因内部连笔折转被误判为“田”或“目”；第 4 例“木”因竖笔末尾带回锋撇钩被误判为“本”；第 6 例自写测试集唯一错例“大”被低置信度（47.9%）误判为“太”。结合结构分析，`SmallResNet` 在下采样跳跃中使用了 `stride = 2` 的 `1 × 1` 卷积，隔行隔列的跳采方式容易丢失细窄笔画，且每阶段仅 1 个残差块尚未充分发挥深层特征精炼的优势，这为后续改进残差结构提供了明确方向。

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

在保持数据集划分、输入尺寸 `(1, 64, 64)` 与 50 epochs 训练预算完全不变的条件下，对改进后的 `SmallResNetV2`（总参数量 698,420）进行训练与测试，其训练与验证分类错误率曲线见 @fig:resnet-v2-error，与 `BasicCNN` 及初版 `SmallResNet` 的核心指标对比见 @tab:resnet-v2-compare，公开测试集混淆矩阵与各类别准确率见 @fig:resnet-v2-cm。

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

实测结果表明，结构优化带来了显著提升。第首先，训练稳定性大幅改善，彻底消除了初版在第 11、14 轮验证准确率跌至 22% \~ 28% 的剧烈抖动，第 6 轮起验证准确率即稳定在 92.75% 以上，并在第 27 轮（`Epoch 27`）早早收敛至最佳验证准确率 *97.35%*（50 轮纯训练总耗时 188.87 s，平均 3.78 s/epoch）。第二，公开测试集 Top-1 准确率提升至 *96.31%*（1,149/1,193，Macro F1 为 96.31%，测试损失降至 0.1285），超越 `BasicCNN`（96.23%）与初版 `SmallResNet`（95.73%），同时高频错例“土 ↔ 士”进一步降至 10 例（`土 → 士` 仅 4 例）；第三，在自写测试集上保持 *99.50%*（199/200）的准确率，此前初版误判的 `test_r08_c10`（“大”）已恢复正确识别，单字推理延迟也由 3.267 ms 优化至 2.165 ms。
