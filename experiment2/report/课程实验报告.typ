// 在本目录运行：typst compile 课程实验报告.typ
// 在 info 中填写封面信息，然后替换正文中的填写提示。
#let info = (
  title: "作业2：基于 RNN 实现图像描述",
  english-title: "Image Captioning with Recurrent Neural Networks",
  college: "民航学院",
  name: "杨君亿",
  student-id: "2024304010",
  course: "计算机视觉与深度学习",
  course-code: "U10M11118.01",
  semester: "2026-2027秋季",
  supervisor: "王鹏 索伟",
  date: "2026年12月10日",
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

// 正文从第 1 页开始，每章单独起页。
#set page(numbering: "1", number-align: center)
#counter(page).update(1)
#show heading.where(level: 1): it => {
  pagebreak(weak: true)
  it
}

= 引言

== 研究目标

本实验旨在研究基于卷积编码器与循环神经网络解码器（Encoder-Decoder）的图像描述生成任务，通过固定预训练 CNN 特征提取器并对比不同循环解码结构，实现为输入照片自动生成描述主体目标及动作的英文语句。具体研究内容如下：

（1）构建公开训练集与自摄生活照片数据集。基于 Flickr8k 或 COCO Caption 等公开图像描述数据集完成词表构建与图像特征缓存，同时自行拍摄不少于 30 张日常照片并编写英文参考描述，按场景划分为验证集与测试集。

（2）实现并对比普通 tanh RNN 与 LSTM 两种序列解码器。在冻结同一预训练 CNN、固定词表、隐藏维度、优化器、学习率及训练预算的条件下，分别训练普通 tanh RNN 与 LSTM 解码器，对比两者的收敛速度、最佳轮次、参数量及推理生成耗时。

（3）定量与定性评估生成描述质量。在相同公开测试集上计算语料级 BLEU-1 与 BLEU-4 指标，并列全部自摄测试照片的参考句与两模型输出，分析典型错词、动作误判或目标遗漏现象。

（4）分析普通 RNN 的训练困难机制。结合普通 tanh RNN 循环权重与 tanh 导数连乘引发的梯度消失/爆炸，以及 LSTM 门控记忆通路特性，结合实测结果分析两者性能相近与出现差距的条件。

== 实验流程

#figure(
  image("figures/experiment2_pipeline.svg", width: 96%),
  caption: [图像描述生成与双解码器对比实验流程],
) <fig:experiment2-pipeline>

= 实验数据与可视化

== 公开训练数据

本实验采用 MS COCO 2017 图像描述数据集（Common Objects in Context 2017）作为训练、验证与公开测试数据来源，使用 train2017（118,287 张图像）、val2017（5,000 张图像）以及对应的人工英文标注文件 captions_train2017.json 与 captions_val2017.json。每张图像通常配有 5 条不同标注者撰写的高质量英文描述，覆盖室内居家、城市交通、饮食餐具、自然动物与人物活动等多样化日常场景。由于 test2017 未公开参考描述，无法直接计算语料级 BLEU 指标。因此，本实验在固定随机种子下从 train2017 中按图像编号独立留出 5,000 张图像作为公开测试集，其余 113,287 张作为训练集，并以val2017 的 5,000 张图像作为验证集。该划分严格保证了训练集与测试集、验证集与测试集之间不存在任何图像编号重叠，同一张图像的全部参考描述均归属于同一子集，且测试集标注仅用于最终定量评估。各子集的样本规模与句长统计如 @tab:coco-split 所示。

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right),
    stroke: none,
    inset: (x: 6pt, y: 5pt),
    table.hline(stroke: 0.8pt),
    [数据集划分], [数据来源], [图像数], [描述条数], [图均描述数], [平均词数],
    table.hline(stroke: 0.5pt),
    [训练集（Train）], [train2017 其余样本], [113,287], [566,738], [5.00], [10.48],
    [验证集（Validation）], [val2017 全部样本], [5,000], [25,014], [5.00], [10.46],
    [公开测试集（Test）], [train2017 中划分], [5,000], [25,015], [5.00], [10.48],
    table.hline(stroke: 0.5pt),
    [合计], [MS COCO 2017], [123,287], [616,767], [5.00], [10.48],
    table.hline(stroke: 0.8pt),
  ),
  caption: [MS COCO 2017 数据集划分与描述句长统计],
) <tab:coco-split>

在数据预处理阶段。对于图像样本，全部样本统一转换为 RGB 三通道格式，缩放至 224 × 224 分辨率，并按照 ImageNet 通道均值（0.485, 0.456, 0.406）与标准差（0.229, 0.224, 0.225）完成标准化后送入冻结的 ResNet50 编码器提取特征。训练时每条参考描述构成一个独立的监督样本，但同一图像对应的 5 条描述共享同一份预提取的图像特征向量，以确保视觉表征一致。对于文本样本，所有英文描述统一转为小写并按英文字母与数字分词。为防止验证集与测试集词频信息泄露，词表严格仅基于训练集的 566,738 条描述构建。训练集原始去重词项共 26,398 个，按最小词频阈值 min_freq = 2 过滤低频生僻词后保留 15,945 个常规词，再加入 4 个特殊控制标记（\<PAD\> 编号 0、\<UNK\> 编号 1、\<START\> 编号 2、\<END\> 编号 3），最终得到词表大小为 15,949。

为直观呈现公开数据集的视觉内容与语言分布特征，@fig:coco-samples 展示了从 train2017 抽取的 6 幅代表性样本及其首条人工参考描述，涵盖野生动物、轨道交通、室内居室、餐饮美食与现代厨房等典型场景；@fig:coco-stats 进一步给出了训练集描述长度分布与高频词前 15 位统计结果。可以看到，训练集描述长度呈明显的右偏单峰分布，平均长度为 10.48 词，中位数为 10 词，95% 分位数为 15 词，最长为 50 词；其中 1～10 词短句占 60.27%，11～20 词中句占 39.12%，21～30 词长句占 0.54%，长度不超过 30 词的样本占比高达 99.93%。因此，本实验将解码器最大生成长度上限统一设定为 30，既覆盖了绝大多数真实描述，又有效控制了循环展开步数与显存开销。同时，高频词统计显示冠词与介词（a、on、of、the、in、with、and、is 等）占据主导，而高频实词与动作词则集中在 man、sitting、two、standing 等高频人物与姿态描述，这与 MS COCO 偏向日常人物及物体空间关系的标注特点高度一致。

#figure(
  image("figures/coco_samples.png", width: 96%),
  caption: [MS COCO 2017 训练集代表性样本与人工参考英文描述示例],
) <fig:coco-samples>

#figure(
  image("figures/coco_stats.svg", width: 96%),
  caption: [MS COCO 2017 训练集描述长度分布（左）与前 15 位高频词统计（右）],
) <fig:coco-stats>

== 自摄验证集与测试集

［说明自摄日常照片总数（≥ 30 张）、按场景划分验证集（如 10 张）与测试集（如 20 张）的方式、每张照片 1\~2 句英文参考描述的编写规范，并展示代表性样本与参考句。］

= 实验模型设计与模型性能分析

== 图像编码器与公共实验设置

为保证普通 tanh RNN 与 LSTM 两种循环解码器在完全一致的视觉表征与训练条件下开展公平对比，本实验采用经典的 Encoder-Decoder 框架，固定预训练卷积神经网络作为图像编码器，并统一两类解码器的特征接入方式、训练策略、推理配置与软硬件运行环境。

本实验选用 torchvision 提供的 ImageNet 预训练 ResNet50（权重版本为 IMAGENET1K_V2）作为图像编码器。ResNet50 由前端卷积干（Conv1 与 MaxPool）及 4 个残差阶段（Conv2_x 至 Conv5_x，依次包含 3、4、6、3 个 Bottleneck 残差块）组成，每个 Bottleneck 残差块采用 1×1 降维卷积、3×3 空间卷积与 1×1 升维卷积的瓶颈结构，在控制计算开销的同时将特征通道逐步扩展至 2048 维。各阶段首个残差块通过 1×1 投影捷径完成空间下采样与通道对齐，其余残差块则采用恒等捷径连接以保障深层特征传递。为获取面向图像描述任务的全局语义向量，本实验移除 ResNet50 末端的 1000 类全连接分类头并替换为恒等映射（Identity），保留全局平均池化（Global Average Pooling, GAP）层，从而将 224 × 224 × 3 的输入图像稳定编码为 2048 维特征向量。编码器全部参数在实验中保持冻结（requires_grad = False），并锁定评估与推理模式（eval 与 inference_mode），避免 BatchNorm 运行统计量在后续阶段发生漂移。ResNet50 图像编码器的整体网络结构及瓶颈残差块细节如 @fig:resnet50-encoder 所示，各阶段网络配置与输出张量尺寸如 @tab:resnet50-arch 所示。

#figure(
  image("figures/resnet50_feature_extraction.svg", width: 80%),
  caption: [冻结预训练 ResNet50 图像编码器网络结构与 Bottleneck 残差块示意],
) <fig:resnet50-encoder>

#figure(
  block(text(size: 10pt)[
    #table(
      columns: (auto, auto, auto, auto),
      align: (left, left, center, center),
      stroke: none,
      inset: (x: 5pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      [网络阶段], [层配置], [残差块数], [输出尺寸（H × W × C）],
      table.hline(stroke: 0.5pt),
      [Input], [RGB 图像缩放与 ImageNet 标准化], [—], [224 × 224 × 3],
      [Conv1], [7×7 Conv，64 通道，Stride = 2，BN + ReLU], [—], [112 × 112 × 64],
      [MaxPool], [3×3 MaxPool，Stride = 2], [—], [56 × 56 × 64],
      [Conv2_x], [Bottleneck（1×1 64 → 3×3 64 → 1×1 256）], [3], [56 × 56 × 256],
      [Conv3_x], [Bottleneck（1×1 128 → 3×3 128 → 1×1 512）], [4], [28 × 28 × 512],
      [Conv4_x], [Bottleneck（1×1 256 → 3×3 256 → 1×1 1024）], [6], [14 × 14 × 1024],
      [Conv5_x], [Bottleneck（1×1 512 → 3×3 512 → 1×1 2048）], [3], [7 × 7 × 2048],
      [GAP], [Global Average Pooling（移除原始 FC 层）], [—], [1 × 1 × 2048（2048 维）],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [冻结 ResNet50 图像编码器各阶段结构与输出张量尺寸],
) <tab:resnet50-arch>

由于图像编码器全程冻结且每张 MS COCO 图像对应 5 条人工描述，若在每个训练轮次重复执行 ResNet50 前向推理将造成大量冗余计算。为此，本实验在本地 RTX 4060 GPU 上开启自动混合精度（AMP），以批大小 32 与 4 线程数据加载一次性完成全量图像特征提取，并按每片 2,048 张图像的规格以 FP16 半精度分片缓存至磁盘。实际运行中，训练集 113,287 张图像共生成 56 个分片，耗时 488.07 s（吞吐率 232.11 img/s）；验证集 5,000 张图像生成 3 个分片，耗时 34.75 s（143.90 img/s）；公开测试集 5,000 张图像生成 3 个分片，耗时 39.01 s（128.18 img/s），全部 123,287 张图像均成功提取且无异常样本。后续训练普通 tanh RNN 与 LSTM 解码器时直接读取本地 FP16 缓存并转为 FP32 参与计算，同一图像的 5 条描述共享同一份视觉特征向量，在大幅缩短训练耗时的同时确保两模型接收完全相同的视觉输入。

在编码器与解码器的衔接以及公共训练、推理策略方面，两类模型严格共享以下设计：首先，2048 维图像特征通过可学习的线性投影层（2048 → 512）映射为循环解码器的初始隐状态 $h_0$（LSTM 解码器额外通过独立线性层映射初始细胞状态 $c_0$），使视觉语义在序列生成起始时刻注入循环状态；其次，词表大小统一为 15,949，词嵌入维度设为 256，循环隐藏层维度设为 512，输出端通过线性分类头（512 → 15,949）预测每个时间步的词表概率分布。训练阶段统一采用 Teacher Forcing 机制，将带有起始标记的真实前缀序列（\<START\>, $w_1$, ..., $w_T$）作为输入，以错位后的目标序列（$w_1$, ..., $w_T$, \<END\>）作为监督标签，并采用交叉熵损失函数配合 ignore_index = 0 屏蔽 \<PAD\> 填充位，避免短句末尾填充标记稀释有效词元的梯度。为抑制循环网络可能出现的梯度爆炸，所有实验统一施加最大范数为 5.0 的全局梯度裁剪，按相同随机种子 42 顺序独立训练两个模型（不同时占用显存），并以验证集损失最低的轮次保存最佳权重。推理阶段统一采用贪心解码（Greedy Decoding）：以图像特征初始化解码器状态后，从 \<START\> 标记出发逐步选取当前步概率最大的词元并反馈至下一时间步，直至输出 \<END\> 或达到最大长度上限 30。本实验统一的软硬件环境与公共超参数配置如 @tab:exp2-common-setup 所示。

#figure(
  block(text(size: 10pt)[
    #table(
      columns: (auto, auto, auto, auto),
      align: (left, left, left, left),
      stroke: none,
      inset: (x: 5pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      [配置项], [参数取值], [配置项], [参数取值],
      table.hline(stroke: 0.5pt),
      [GPU 硬件], [NVIDIA RTX 4060（8 GB）], [图像编码器], [ResNet50（冻结，IMAGENET1K_V2）],
      [操作系统], [Windows 11], [图像特征维度], [2048（FP16 离线分片缓存）],
      [深度学习框架], [PyTorch 2.15.0+cu132], [词表 / 嵌入 / 隐层], [15,949 / 256 / 512],
      [视觉工具库], [Torchvision 0.29.2+cu132], [批大小 / 轮数], [128 / 20 Epochs],
      [Python 环境], [Python 3.13.5], [优化器 / 学习率], [Adam / 0.001],
      [评估工具库], [pycocoevalcap 1.2], [梯度裁剪 / 长度], [5.0 / 30 Tokens],
      [随机种子], [42（划分与训练复现）], [损失 / 推理策略], [CrossEntropy（忽略 PAD）/ 贪心],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [图像描述双解码器对比实验的统一软硬件环境与公共超参数],
) <tab:exp2-common-setup>

== 普通 tanh RNN 解码器

=== 模型设计

［绘制/说明普通 tanh RNN 解码器结构与状态更新公式。］

=== 实验结果与性能分析

［展示训练与验证误差曲线，报告参数量、最佳轮次、每轮训练时间与单图生成耗时。］

== LSTM 解码器

=== 模型设计

［绘制/说明 LSTM 解码器结构（遗忘门、输入门、输出门与细胞状态通路）。］

=== 实验结果与性能分析

［展示训练与验证误差曲线，报告参数量、最佳轮次、每轮训练时间与单图生成耗时。］

== 两种解码器对比与普通 RNN 训练困难分析

［放一张汇总三线表对比普通 tanh RNN 与 LSTM 的参数量、最佳轮次、每轮耗时、单图生成耗时及收敛情况；结合循环权重与 tanh 导数连乘、LSTM 门控记忆通路解释实测差距及在何种条件下表现相近或拉开差距。］

= 图像描述生成结果与案例分析

== 公开测试集 BLEU 评估

［报告在同一公开测试集上的语料级 BLEU-1 与 BLEU-4 指标对比表。］

== 自摄测试集输出并列与错误分析

［并列展示全部自摄测试图的参考句与普通 RNN、LSTM 的生成结果，挑选至少 3 个典型案例分析错词、动作误判或目标遗漏原因。］

= 实验中遇到的问题与解决过程

［记录实验过程中遇到的异常现象、排查思路、解决办法及改动前后指标对比。］

= 实验结论

［结合实测结果逐条回答引言中的四个研究目标，说明两种解码器的适用条件及后续改进方向。］

// 完成选做加分项时，取消以下注释。
// = 选做加分项
// == 贪心解码与束搜索（Beam Search, k = 3）对比
// == 手写循环单元与时间反向传播（BPTT）梯度核对
// == 空间注意力机制引入与注意力图可视化

= 附录：复现材料与代码说明

== 提交目录与代码文件结构

［列出 `experiment2/` 下的源码、数据集划分、模型权重、结果目录及报告文件结构。］

== 环境依赖与代码复现说明

［列出环境依赖与训练、评估、推理复现命令。］
