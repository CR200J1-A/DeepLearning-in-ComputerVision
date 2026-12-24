// 在本目录运行：typst compile 课程实验报告.typ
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
  date: "2026年12月20日",
)

#set document(title: info.title, author: info.name)
// 校徽水印置于正文下方，用白色蒙层控制校徽在白纸上的可见度。
#let watermark-opacity = 7%
#let watermark-size = 12cm
#let watermark = box(width: watermark-size, height: watermark-size)[
  #place(center + horizon, image("NWPU_logo.jpg", width: 100%, height: 100%, fit: "contain"))
  #place(center + horizon, rect(width: 102%, height: 102%, stroke: none,
    fill: rgb(100%, 100%, 100%, 100% - watermark-opacity)))
]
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
#show heading.where(level: 1): set block(above: 22pt, below: 14pt)
#show heading.where(level: 2): set block(above: 16pt, below: 10pt)
#show heading.where(level: 3): set block(above: 14pt, below: 9pt)
#set figure(gap: 0.5em)
#show figure.caption: set text(size: 10pt)
#show figure.caption: set par(first-line-indent: 0pt, leading: 0.35em, spacing: 0pt)
#show figure: set block(above: 0.6em, below: 0.6em)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: table): set block(breakable: true)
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
    columns: (auto, auto),
    align: (left + horizon, left + horizon),
    stroke: none,
    inset: (x: 0pt, y: 8pt),
    column-gutter: 0.4cm,
    [#text(font: "SimHei")[姓　　名：]], [#info.name],
    [#text(font: "SimHei")[学　　号：]], [#info.student-id],
    [#text(font: "SimHei")[课　　程：]], [#info.course],
    [#text(font: "SimHei")[课程代码：]], [#info.course-code],
    [#text(font: "SimHei")[学　　期：]], [#info.semester],
    [#text(font: "SimHei")[指导教师：]], [#info.supervisor],
    [#text(font: "SimHei")[实验结果网站：]], [#link("https://cr200j1-a.github.io/DeepLearning-in-ComputerVision/")[#text(fill: rgb("#1d4ed8"), size: 11pt)[#underline[https://cr200j1-a.github.io/DeepLearning-in-ComputerVision/]]]],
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
#set page(numbering: "1", number-align: center, background: align(center + horizon, watermark))
#counter(page).update(1)
#show heading.where(level: 1): it => {
  pagebreak(weak: true)
  it
}

= 引言

== 研究目标

图像描述生成要求模型识别画面中的主体、动作和空间关系，并用自然语言表达。以站台上的两列列车为例，模型即使识别出列车，也可能遗漏数量或把停靠写成行驶。本实验固定图像编码器，考察循环解码器如何影响描述质量，具体目标如下。

（1）构建训练与评估数据集。按图像划分 MS COCO 2017 数据，使用训练集建立词表并缓存图像特征。另为 31 张自摄照片编写英文描述，按场景划分验证集和测试集。

（2）比较普通 tanh RNN（下文简称 RNN）与 LSTM。统一输入特征、隐藏维度、优化器和训练轮数，比较验证损失、词元准确率、参数量与训练和推理耗时。

（3）评估生成质量。计算语料级 BLEU，按参考句长度比较两种模型，并结合 21 张自摄测试照片分析主体遗漏、动作误判和短语重复等错误。

（4）分析梯度传播。结合循环单元的状态更新公式与梯度范数，考察序列长度对两种模型的影响，并用手写时间反向传播（BPTT）核对梯度。

== 实验流程

先提取并缓存图像特征，再分别训练两种解码器，根据验证损失选择权重。测试时结合语料级指标和逐图案例评价模型。扩展实验进一步比较贪心解码与束搜索，核对手写梯度，并考察空间注意力对描述内容的影响。

#figure(
  image("figures/experiment2_pipeline.svg", width: 78%),
  caption: [图像描述生成与双解码器对比实验流程],
) <fig:experiment2-pipeline>

= 实验数据与可视化

== 公开训练数据

本实验使用 MS COCO 2017 的图像和英文描述。由于官方 test2017 未公开参考句，实验从 train2017 的 118,287 张图像中随机留出 5,000 张作为测试集，其余图像用于训练，val2017 全部用于验证。下文将这一留出集称为公开测试集。划分时固定随机种子为 42，同一图像的所有描述都归入同一子集。经图像编号核对，三个子集互不重叠。

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right),
    stroke: none,
    inset: (x: 6pt, y: 5pt),
    table.hline(stroke: 0.8pt),
    [数据集划分], [数据来源], [图像数], [描述条数], [图均描述数], [平均词数],
    table.hline(stroke: 0.5pt),
    [训练集], [train2017 其余样本], [113,287], [566,746], [5.00], [10.48],
    [验证集], [val2017 全部样本], [5,000], [25,014], [5.00], [10.46],
    [公开测试集], [train2017 中留出], [5,000], [25,007], [5.00], [10.48],
    table.hline(stroke: 0.5pt),
    [合计], [MS COCO 2017], [123,287], [616,767], [5.00], [10.48],
    table.hline(stroke: 0.8pt),
  ),
  caption: [MS COCO 2017 数据集划分与描述句长统计],
) <tab:coco-split>

每条描述构成一个训练样本，同一图像的多条描述共享视觉特征。分词时先将英文转为小写，再提取连续的字母和数字。训练集共有 26,347 个不同词项，其中 15,944 个至少出现两次。加入填充、未知词、起始和结束标记（编号依次为 0 至 3）后，词表共有 15,948 项。验证集和测试集不参与词表构建。

训练集描述平均长 10.48 词，中位数为 10 词，第 95 百分位数为 15 词，最长为 50 词。由于 99.93% 的描述不超过 30 词，实验将最大解码步数设为 30。其中，1 至 10 词、11 至 20 词和 21 至 30 词的描述分别占 60.27%、39.12% 和 0.54%。高频词中，除冠词和介词外，人物和姿态相关的词也较常见，如 man、sitting 和 standing。


#figure(
  image("figures/coco_samples.png", width: 88%),
  caption: [MS COCO 2017 训练集代表性样本与人工参考英文描述示例],
) <fig:coco-samples>

#figure(
  image("figures/coco_stats.svg", width: 72%),
  caption: [MS COCO 2017 训练集描述长度分布与前 15 位高频词统计],
) <fig:coco-stats>


== 自摄验证集与测试集

自摄数据集共 31 张照片，涵盖 10 类场景，其中交通运输类最多，共 10 张，动物与宠物、户外街道各 4 张。每张照片均记录场景、子类、难度和光照条件，并配有 5 条英文描述。按场景分层划分后，验证集有 10 张，测试集有 21 张。自摄数据不参与训练或词表构建。

按辨识难度划分，简单、中等和困难样本分别有 9、14 和 8 张。按光照条件划分，明亮室内有 12 张，阴天和晴天自然光各 5 张，舞台灯光、夜间弱光、夜间人工照明和遮蔽日光各 2 张，雾霾日光有 1 张。

#figure(
  block(text(size: 10pt)[
    #table(
      columns: (auto, auto, auto, auto, auto, auto, auto),
      align: (left, center, center, center, center, center, left),
      stroke: none,
      inset: (x: 5pt, y: 3pt),
      table.hline(stroke: 0.8pt),
      [自摄子集], [图像数], [描述条数], [场景数], [easy], [medium], [hard],
      table.hline(stroke: 0.5pt),
      [验证集], [10], [50], [7], [3], [5], [2],
      [测试集], [21], [105], [9], [6], [9], [6],
      table.hline(stroke: 0.5pt),
      [合计], [31], [155], [10], [9], [14], [8],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [自摄图像数据集按场景分层划分与难度分布统计],
) <tab:own-split>

自摄验证集包含编号 1、3、5、6、7、8、10、14、18、22 的 10 张图像；自摄测试集包含编号 2、4、9、11 至 13、15 至 17、19 至 21、23 至 31 的 21 张图像。

标注时优先记录可见的主体、动作、数量和空间关系。例如，9 号和 12 号照片中的人物闭着眼睛，单帧图像不足以判断是否睡着，因此用 eyes closed 描述。评估使用全部 5 条参考句，逐图对照表仅展示第一条，完整标注见附录 B。

#figure(
  image("figures/own_samples_2x3.png", width: 77%),
  caption: [自摄数据集代表性样本及规范化首要英文参考描述示例],
) <fig:own-samples>

= 实验模型设计与模型性能分析

== 图像编码器与公共实验设置

将图像转为 RGB 格式并缩放至 224×224 像素。按 ImageNet 的通道均值（0.485、0.456、0.406）和标准差（0.229、0.224、0.225）进行标准化。

编码器采用 torchvision 的 ResNet50，加载 IMAGENET1K_V2 权重。移除分类层后，全局平均池化将 7×7×2048 的特征图压缩为 2048 维向量。提取特征时冻结参数并使用评估模式，保持批归一化层的统计量不变。

#figure(
  image("figures/resnet50_feature_extraction.svg", width: 72%),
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
      [网络阶段], [层配置], [残差块数], [输出尺寸 H×W×C],
      table.hline(stroke: 0.5pt),
      [Input], [RGB 图像缩放与 ImageNet 标准化], [—], [224×224×3],
      [Conv1], [7×7 卷积，64 通道，Stride = 2，BN 与 ReLU], [—], [112×112×64],
      [MaxPool], [3×3 最大池化，Stride = 2], [—], [56×56×64],
      [Conv2_x], [Bottleneck 残差块，通道 64→64→256], [3], [56×56×256],
      [Conv3_x], [Bottleneck 残差块，通道 128→128→512], [4], [28×28×512],
      [Conv4_x], [Bottleneck 残差块，通道 256→256→1024], [6], [14×14×1024],
      [Conv5_x], [Bottleneck 残差块，通道 512→512→2048], [3], [7×7×2048],
      [GAP], [全局平均池化，移除原始全连接层], [—], [1×1×2048],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [冻结 ResNet50 图像编码器各阶段结构与输出张量尺寸],
) <tab:resnet50-arch>

编码器的输出在各轮训练中保持不变，因此只需为每张图像计算一次特征。提取时使用自动混合精度，批大小为 32，每 2,048 张图像保存为一个 FP16 分片。训练集、验证集和测试集分别生成 56、3、3 个分片，耗时分别为 488.07、34.75、39.01 秒。

两种解码器均将图像向量投影为初始隐状态，LSTM 另用独立投影初始化细胞状态。训练采用教师强制（teacher forcing），即给定真实的前缀预测下一个词元。交叉熵损失忽略填充位。反向传播后，将参数梯度的全局范数裁剪至不超过 5。

每轮结束后在 COCO 验证集上计算损失，保留损失最低的权重。推理从起始标记开始，每步选择概率最高的词元作为下一步输入，遇到结束标记或达到 30 步时停止。除束搜索实验外，各模型均使用这一贪心策略。

#figure(
  block(breakable: true, text(size: 8.8pt)[
    #set par(justify: false)
    #table(
      columns: (auto, auto, auto, auto),
      align: (left, left, left, left),
      stroke: none,
      inset: (x: 4pt, y: 3.5pt),
      table.hline(stroke: 0.8pt),
      [配置项], [参数取值], [配置项], [参数取值],
      table.hline(stroke: 0.5pt),
      [GPU 硬件], [RTX 4060 Laptop 8 GB], [图像编码器], [ResNet50 冻结],
      [操作系统], [Windows 11], [编码器权重], [IMAGENET1K_V2，2048 维],
      [深度学习框架], [PyTorch 2.15.0+cu132], [词表 / 嵌入 / 隐层], [15,948 / 256 / 512],
      [视觉工具库], [Torchvision 0.29.2+cu132], [批大小 / 轮数], [128 / 20 轮],
      [Python 环境], [Python 3.13.5], [优化器 / 学习率], [Adam / 0.001],
      [评估工具库], [pycocoevalcap 1.2], [梯度裁剪 / 长度上限], [5.0 / 30 词元],
      [随机种子], [42], [损失 / 默认推理], [忽略填充交叉熵 / 贪心解码],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [图像描述双解码器对比实验的统一软硬件环境与公共超参数],
) <tab:exp2-common-setup>

== 普通 tanh RNN 解码器

=== 模型设计

RNN 先将图像特征 $f in RR^2048$ 映射为初始隐状态 $h_0$。在第 $t$ 步，模型根据词嵌入 $x_t in RR^256$ 和上一隐状态 $h_(t-1) in RR^512$ 更新隐状态，再计算词表中每个词元的得分 $z_t$。

$ h_0 = tanh(W_("img") f + b_("img")) $

$ h_t = tanh(W_(i h) x_t + b_(i h) + W_(h h) h_(t-1) + b_(h h)) $

$ z_t = W_("out") h_t + b_("out") $

图像信息仅在初始化时输入。生成后续词元时，模型需要在同一个隐状态中保留视觉信息并更新语言上下文。

#figure(
  image("figures/vanilla_rnn_architecture.svg", width: 68%),
  caption: [普通 tanh RNN 图像描述解码器网络结构与单个循环单元示意],
) <fig:vanilla-rnn-arch>

=== 实验结果与性能分析

RNN 在第 3 轮取得最低验证损失 2.5759。此后训练损失继续下降，至第 11 轮达到 2.2404，验证损失却开始回升。到第 20 轮，训练损失也回升至 2.3202。延长训练未能改善验证表现，后期的训练波动还需结合梯度和学习率记录分析。

#figure(
  image("figures/rnn_curves.png", width: 85%),
  caption: [普通 tanh RNN 解码器训练与验证损失及词元准确率曲线],
) <fig:rnn-curves>


== LSTM 解码器

=== 模型设计

LSTM 使用独立的细胞状态 $c_t in RR^512$。输入门 $i_t$ 和遗忘门 $f_t$ 分别调节新信息的写入和旧信息的保留，输出门 $o_t$ 控制隐状态的输出。令 $g_t$ 为候选细胞状态，$sigma$ 为 sigmoid 函数。

#block[
  #show math.equation: set block(above: 3pt, below: 3pt)
$ i_t = sigma(W_(i i) x_t + b_(i i) + W_(h i) h_(t-1) + b_(h i)) $

$ f_t = sigma(W_(i f) x_t + b_(i f) + W_(h f) h_(t-1) + b_(h f)) $

$ g_t = tanh(W_(i g) x_t + b_(i g) + W_(h g) h_(t-1) + b_(h g)) $

$ o_t = sigma(W_(i o) x_t + b_(i o) + W_(h o) h_(t-1) + b_(h o)) $

$ c_t = f_t dot.o c_(t-1) + i_t dot.o g_t, quad h_t = o_t dot.o tanh(c_t) $
]

沿细胞状态的直接传递路径，梯度逐元素乘以遗忘门的值。当该值接近 1 时，这条路径有助于保留较早时间步的信息。

#figure(
  image("figures/lstm_architecture.svg", width: 65%),
  caption: [LSTM 图像描述解码器网络结构与门控细胞单元示意],
) <fig:lstm-arch>

=== 实验结果与性能分析

LSTM 也在第 3 轮取得最低验证损失 2.3485。到第 20 轮，训练损失降至 1.4782，验证损失却升至 2.8373。训练集与验证集的损失差扩大到 1.3591，显示出明显的过拟合。

#figure(
  image("figures/lstm_curves.png", width: 88%),
  caption: [LSTM 解码器训练与验证损失及词元准确率曲线],
) <fig:lstm-curves>

== 两种解码器对比与普通 RNN 训练困难分析

两种模型在第 3 轮的验证损失相差 0.2274，LSTM 的词元准确率高出 2.99 个百分点。若直接比较第 20 轮，LSTM 的验证损失反而比 RNN 高 0.1306。因此，采用相同的权重选择规则会直接影响比较结论。 LSTM 比 RNN 多 2,231,808 个参数（约 16.3%），每轮多用 11.50 秒（约 8.6%）。单图耗时在缓存特征上预热 50 次后测量 500 次，不含图像编码。

#figure(
  block(text(size: 10pt)[
    #table(
      columns: (auto, auto, auto),
      align: (left, center, center),
      stroke: none,
      inset: (x: 8pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      [对比指标], [普通 tanh RNN], [LSTM],
      table.hline(stroke: 0.5pt),
      [总参数量], [13,707,340], [15,939,148],
      [最佳验证轮次], [3], [3],
      [最佳验证损失], [2.5759], [2.3485],
      [第 3 轮验证词元准确率], [47.21%], [50.20%],
      [第 20 轮训练损失], [2.3202], [1.4782],
      [第 20 轮验证损失], [2.7067], [2.8373],
      [平均每轮训练耗时], [132.96 s], [144.46 s],
      [总训练耗时], [2,659.20 s], [2,889.20 s],
      [单图推理耗时], [11.241 ms], [11.770 ms],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [普通 tanh RNN 与 LSTM 解码器训练及推理性能综合对比],
) <tab:rnn-vs-lstm-summary>

#pagebreak(weak: true)
令 $J_t$ 表示当前隐状态对上一隐状态的雅可比矩阵。对 RNN，末步状态相对于初始状态的导数按时间逆序连乘。

$ J_t = op("diag")(1 - h_t^2) W_(h h), quad (partial h_T) / (partial h_0) = J_T J_(T-1) dots.c J_1 $

当 tanh 接近饱和时，导数趋近于零。循环权重也可能放大某些方向的梯度。RNN 循环矩阵的最大奇异值为 7.86，只给出单步放大的上界。LSTM 的合并矩阵包含多组门控权重，最大奇异值为 39.2436，不能据两者的奇异值直接比较梯度稳定性。

加载第 3 轮权重，固定随机种子 123，生成一批 16 条随机输入序列。针对不同长度截取同一批序列的前缀，以末步隐状态所有分量之和为标量目标，计算目标对初始状态的梯度范数。

#figure(
  block(text(size: 10pt)[
    #table(
      columns: (auto, auto, auto, auto),
      align: (center, right, right, right),
      stroke: none,
      inset: (x: 8pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      [序列长度 T], [RNN h₀ 梯度范数], [LSTM h₀ 梯度范数], [LSTM c₀ 梯度范数],
      table.hline(stroke: 0.5pt),
      [5], [380.26], [124.91], [28.78],
      [10], [685.36], [43.63], [22.67],
      [15], [1,422.07], [43.27], [22.88],
      [20], [877.25], [40.35], [21.20],
      [25], [1,486.87], [51.95], [25.34],
      [30], [1,924.56], [41.12], [21.41],
      [40], [1,359.66], [55.24], [30.65],
      [50], [1,337.36], [74.65], [40.45],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [已训练权重下末端梯度回传至初始状态的 L2 范数随序列长度变化],
) <tab:grad-decay>

#figure(
  image("figures/gradient_decay_rnn_vs_lstm.png", width: 72%),
  caption: [已训练普通 tanh RNN 与 LSTM 在不同序列长度下的初始状态梯度范数曲线],
) <fig:grad-decay>

从 5 步到 30 步，RNN 的初始隐状态梯度范数由 380.26 增至 1,924.56，在 20 步时曾回落。LSTM 在 10 至 50 步间的隐状态梯度范数为 40.35 至 74.65。该测试显示 RNN 对输入长度更敏感。测试使用随机输入，测量的是初始状态梯度，训练时的裁剪则作用于参数梯度。因此，这组结果无法直接解释后期损失回升或 BLEU 差异。

= 图像描述生成结果与案例分析

== 公开测试集 BLEU 评估

在 5,000 张测试图像上，用 pycocoevalcap 对生成句与 25,007 条参考句计算语料级 BLEU，以下均以百分数表示。按每张图像最长参考句的词数分组，每张图像只计入一组。

#figure(
  block(text(size: 10pt)[
    #table(
      columns: (auto, auto, auto, auto, auto, auto),
      align: (left, center, center, center, center, center),
      stroke: none,
      inset: (x: 6pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      [模型], [测试集图像数], [BLEU-1], [BLEU-2], [BLEU-3], [BLEU-4],
      table.hline(stroke: 0.5pt),
      [普通 tanh RNN], [5,000], [67.42%], [49.53%], [35.05%], [24.60%],
      [LSTM], [5,000], [69.95%], [52.26%], [37.61%], [26.89%],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [MS COCO 2017 公开测试集整体语料级 BLEU 指标对比],
) <tab:coco-bleu-overall>

#figure(
  block(text(size: 10pt)[
    #table(
      columns: (auto, auto, auto, auto, auto, auto),
      align: (left, center, center, center, center, center),
      stroke: none,
      inset: (x: 6pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      [参考句长度分桶], [图像数], [RNN BLEU-1], [LSTM BLEU-1], [RNN BLEU-4], [LSTM BLEU-4],
      table.hline(stroke: 0.5pt),
      [短句 1 至 10 词], [534], [63.61%], [67.00%], [24.22%], [26.12%],
      [中句 11 至 20 词], [4,300], [67.79%], [70.26%], [24.65%], [27.11%],
      [长句 21 词及以上], [166], [69.97%], [71.06%], [24.29%], [23.55%],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [公开测试集按句长分桶的 BLEU-1 与 BLEU-4 对比],
) <tab:coco-bleu-buckets>

LSTM 的四项 BLEU 均高于 RNN，其中 BLEU-4 提高 2.29 个百分点。在占测试集 86% 的中间组，BLEU-4 提高 2.46 个百分点。最长组仅有 166 张图像，LSTM 的 BLEU-4 低 0.74 个百分点。分组依据是人工参考句长度，无法据此判断模型实际生成长句的能力。 下图末组沿用绘图脚本的“21–30”标签，实际统计包含所有超过 20 词的样本，其中 16 张图像的最长参考句超过 30 词。

#figure(
  image("figures/rnn_vs_lstm_comparison.png", width: 92%),
  caption: [普通 tanh RNN 与 LSTM 的验证损失、公开测试集 BLEU 与长度分桶对比],
) <fig:rnn-vs-lstm-comp>

== 自摄测试集输出并列与错误分析

使用公开验证集选出的权重，对 21 张自摄测试照片进行贪心解码。每张照片的 5 条参考句均参与评估，分词后平均每句 16.56 词。RNN 的 BLEU-1 至 BLEU-4 依次为 34.35%、23.69%、15.02% 和 8.63%，LSTM 则为 35.98%、23.32%、13.31% 和 6.63%。与公开测试集相比，两种模型的 BLEU-4 排名发生了变化。

RNN 和 LSTM 平均生成 9.62 和 10.19 词，生成总长度分别为 202 和 214 词。评估程序逐图选取长度最接近生成句的参考句，两种模型对应的有效参考总长度均为 316 词。长度比分别为 0.639 和 0.677，两者都受到简短惩罚。

LSTM 的长度惩罚较轻，但 151 个候选四词片段中只有 2 个匹配，RNN 则在 139 个中匹配了 4 个。匹配数很少，高阶 BLEU 容易受个别样本影响。下表列出每张照片的第一条参考句和两种模型的实际输出。

#figure(
  kind: table,
  block(breakable: true, text(size: 9pt)[
    #set par(first-line-indent: 0pt, justify: false, leading: 0.25em)
    #table(
      columns: (1cm, 1.9cm, 4.7cm, 3.6cm, 3.9cm),
      align: (center, left, left, left, left),
      stroke: none,
      inset: (x: 3.5pt, y: 4.6pt),
      table.header(
        table.hline(stroke: 0.8pt),
        [编号], [场景类别], [首要英文参考句], [普通 tanh RNN 输出], [LSTM 输出],
        table.hline(stroke: 0.5pt),
      ),
      [2], [traffic], [Two cars drive ahead along a dark highway at night with illuminated taillights and a green exit sign.], [a picture taken from behind a large building], [a night shot of a street with a night scene of a night scene],
      [4], [traffic], [A crowd of people walks down stairs toward a train station platform between two parked trains.], [a crowd of people standing around a train], [a group of people standing around a train station],
      [9], [portrait], [A young man wearing glasses and a white shirt sits leaning against a beige wall with his eyes closed.], [a man in a white shirt and black tie sitting on a bed], [a man laying in bed with a white shirt and a white shirt],
      [11], [street], [A person in a black hoodie and tan pants stands on a sidewalk carrying a white tote bag.], [a man on a skateboard in a street], [a man riding a skateboard down a street next to a building],
      [12], [workspace], [A young man in a black hoodie leans back in a chair with eyes closed while another man uses a phone.], [a woman sitting in a chair holding a laptop], [a group of people sitting at a table with laptops],
      [13], [indoor], [A young man in a gray hoodie eats a wrapped flatbread at a white cafeteria table.], [a young boy sitting at a table with a plate of food], [a boy is sitting at a table with a plate of food],
      [15], [traffic], [Two white high-speed trains stand parked beside a station platform at night as a man pulls a cart.], [a train on a train track near a building], [a train that is sitting on the tracks],
      [16], [street], [A yellow city bus stops on a busy urban street beneath an arched pedestrian overpass.], [a group of people standing in front of a bus], [a group of people walking down a street with a bus],
      [17], [object], [A light blue tray holds a pot of rice with meat, egg, and green onions beside vegetables and soup.], [a bowl of food with a spoon and a spoon], [a tray of food that includes rice and vegetables],
      [19], [traffic], [People stand and walk along a covered train station platform beside tracks with tanker railcars.], [a crowd of people walking across a street], [a group of people standing around a train station],
      [20], [traffic], [Green passenger trains stand parked beside numbered platforms inside a large train station seen from above.], [a group of people standing in front of a building], [a train station with a train going through the station],
      [21], [street], [Several yellow tower cranes rise behind a construction site below mountains while people ride scooters on a road.], [a street with a traffic light and a building], [a street sign on a pole on a street],
      [23], [animal], [A small brown rabbit sits on top of a white washing machine facing the camera.], [a toy turtle is sitting on a table], [a small white and orange cat sitting on a table],
      [24], [event], [A young person in a white hoodie stands on a stage playing an acoustic guitar behind a microphone.], [a group of people standing around a fire hydrant], [a man and a woman are holding a guitar],
      [25], [animal], [A man in a red-brimmed hat walks on a road beside a large white yak wearing red cloth.], [a man on a horse and a cow in a field], [a man riding a white horse down a street],
      [26], [animal], [A white cat with blue eyes and a pink nose lies on a dark surface looking at the camera.], [a cat sitting on a car hood next to a car], [a cat sitting in a car looking out the window],
      [27], [traffic], [A green and blue city bus sits beside bushes and a tree on a sunny street.], [a bus is parked in front of a building], [a city street with a bus and a car driving down it],
      [28], [nature], [Clusters of purple and green grapes hang from leafy vines beneath a wooden trellis.], [a plant in a garden with a bunch of leaves], [a bunch of plants that are in a tree],
      [29], [workspace], [A young man wearing glasses and earphones sits at a desk looking at a laptop screen.], [a woman sitting at a desk with a laptop], [a man sitting at a desk with a laptop computer],
      [30], [portrait], [Two men in dark suits and red ties stand side by side before flags and a framed painting.], [two men in suits and ties standing in front of a building], [a man and a woman are standing next to each other],
      [31], [traffic], [A group of people stands beside the open door of a parked white and blue coach bus.], [a group of people standing outside of a bus], [a group of people standing around a bus],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [全部 21 张自摄测试照片的首要参考句与双模型贪心生成结果对比],
) <tab:own-test-all>

以下四个案例分别展示了场景信息缺失、类别误判、主体遗漏和动作关系错误。

（1）2.jpg（夜间道路与短语重复）。参考句提到两辆车、尾灯和出口标志。RNN 将场景描述为建筑物背面。LSTM 提到了夜晚和街道，却重复生成 a night scene，也没有说出车辆。

（2）23.jpg（主体与支撑物误判）。一只棕色兔子坐在白色洗衣机上。RNN 生成 toy turtle，LSTM 生成 cat，两者都把洗衣机写成 table。两句都保留了“坐在某物上”的关系，却认错了关系两端的物体。

（3）24.jpg（乐器识别与人数错误）。RNN 漏掉吉他，生成了画面中没有的消防栓。LSTM 识别出 guitar，却把一名演奏者写成一男一女，也没有提到舞台和麦克风。

（4）25.jpg（物种与动作关系误判）。参考句描述男子在白牦牛旁行走。RNN 同时写到马和牛，LSTM 保留了白色这一属性，却把牦牛写成马，并把并排行走写成骑乘。

= 实验中遇到的问题与解决过程

本实验主要处理了特征重复计算、权重选择、评估口径和生成重复四个问题。

（1）同一图像对应多条描述，逐条在线编码会重复计算。由于 ResNet50 的参数保持冻结，实验按图像编号缓存特征，训练时读取对应分片。采用该流程后，RNN 和 LSTM 每轮训练分别耗时 132.96 秒和 144.46 秒。

（2）两种模型的验证损失均在第 3 轮达到最低点。为观察后期训练行为，实验保留完整的 20 轮训练曲线，同时单独保存验证损失最低的权重，用于后续测试。

（3）训练集的句长分布以单条描述为单位，测试集分组则以图像为单位。核查评估脚本时发现，最长组没有设置 30 词的上限。因此，分组统计按实际代码标为“21 词及以上”，并在图旁说明原标签与统计范围的差异。

（4）LSTM 在部分自摄照片上反复生成相同的二元组。引入束宽为 3 的束搜索后，公开测试集重复率由 11.14% 降至 7.04%。自摄照片中仍有新增重复的情况，需要结合生成内容判断改进效果。

= 实验结论

本实验比较了固定图像特征下两种循环解码器的表现，并通过自摄照片考察模型在不同场景中的错误。

（1）按图像划分后，训练集、验证集与公开测试集分别包含 113,287、5,000 和 5,000 张图像，三个子集互不重叠。自摄照片独立于训练过程，提供了 10 张验证样本和 21 张测试样本。

（2）在相同隐藏维度和训练轮数下，LSTM 每轮多用 11.50 秒，最低验证损失比 RNN 低 0.2274。两者均在第 3 轮取得最低验证损失，继续训练对 LSTM 的验证表现影响更大。

（3）在公开测试集上，LSTM 的 BLEU-4 为 26.89%，比 RNN 高 2.29 个百分点。在自摄测试集上，LSTM 的 BLEU-4 反而低 2.00 个百分点。结合四词片段的匹配数和逐图错误，现有样本不足以判断两种模型在新场景中的总体排名。

（4）随机序列测试中，RNN 初始隐状态的梯度范数随长度波动较大，LSTM 在 10 至 50 步间的变化较小。要检验梯度波动与训练损失的关系，还需在真实描述上记录裁剪前的梯度范数及触发裁剪的比例。

后续实验可固定数据划分，用至少 3 个随机种子重复训练，报告均值和标准差。对测试图像进行配对自助抽样，每次保留该图的全部参考句并重算语料级 BLEU，给出模型差值的 95% 置信区间。

为区分模型容量与结构的影响，可增加参数量接近的 RNN 对照。注意力实验可保留相同的门控和上下文输入，仅将学习到的空间权重替换为均匀权重。扩充自摄集时，可平衡场景与光照，并在隐藏模型名称后分别统计主体、数量和动作错误。

= 选做加分项

== 贪心解码与束搜索对比

固定第 3 轮 LSTM 权重、输入特征和 30 步解码上限。贪心解码每步保留一个词，束搜索保留得分最高的 3 条候选序列。为减轻对短句的偏好，用长度归一化的累计对数概率排序。

$ S(y) = (sum_(t=1)^N log P(y_t | y_(<t), f)) / (max(1, L)^0.7) $

其中 $N$ 为已评分的词元数，$L$ 为生成序列中不含起止标记的词元数。结束标记计入对数概率。若句中出现相邻相同词，或同一二元组出现两次及以上，则记为重复句。重复率为重复句占全部生成句的比例。

#figure(
  block(text(size: 10pt)[
    #table(
      columns: (auto, auto, auto, auto, auto, auto, auto, auto),
      align: (left, center, center, center, center, center, center, center),
      stroke: none,
      inset: (x: 4.5pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      [解码策略], [BLEU-1], [BLEU-2], [BLEU-3], [BLEU-4], [平均句长], [重复率], [单图耗时],
      table.hline(stroke: 0.5pt),
      [贪心解码], [69.95%], [52.26%], [37.61%], [26.89%], [9.63], [11.14%], [4.323 ms],
      [束搜索 k = 3], [69.26%], [51.77%], [38.23%], [28.35%], [9.86], [7.04%], [15.144 ms],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [MS COCO 2017 公开测试集 5,000 张图像上 LSTM 贪心解码与束搜索对比],
) <tab:beam-coco>

在 COCO 测试集上，束搜索使 BLEU-4 提高 1.46 个百分点，重复率下降 4.10 个百分点，但 BLEU-1 和 BLEU-2 分别下降 0.69 和 0.49 个百分点。单图耗时约为贪心解码的 3.5 倍。本节计时采用 200 张图像，与第 3 章的预热次数和样本数不同，速度仅在同一张表内比较。 在 21 张自摄测试照片上，单图耗时由 4.882 ms 增至 18.994 ms，BLEU-4 却从 6.63% 降至 6.06%。

#figure(
  block(breakable: true, text(size: 7.2pt)[
    #set par(first-line-indent: 0pt, justify: false, leading: 0.25em)
    #table(
      columns: (0.7cm, 6.2cm, 6.2cm, 1.6cm),
      align: (center, left, left, center),
      stroke: none,
      inset: (x: 3.5pt, y: 2.4pt),
      table.header(
        table.hline(stroke: 0.8pt),
        [编号], [LSTM 贪心解码输出], [LSTM 束搜索 k = 3 输出], [主要变化],
        table.hline(stroke: 0.5pt),
      ),
      [2], [a night shot of a street with a night scene of a night scene], [a night view of a city street with a traffic light], [消除重复],
      [4], [a group of people standing around a train station], [a group of people standing around a train station], [无变化],
      [9], [a man laying in bed with a white shirt and a white shirt], [a man laying in bed with a remote control], [消除重复],
      [11], [a man riding a skateboard down a street next to a building], [a man riding a skateboard down the side of a road], [无重复],
      [12], [a group of people sitting at a table with laptops], [a group of people sitting at a table with laptops], [无变化],
      [13], [a boy is sitting at a table with a plate of food], [a little boy sitting at a table with food], [无重复],
      [15], [a train that is sitting on the tracks], [a passenger train that is stopped at a station], [动作更准],
      [16], [a group of people walking down a street with a bus], [a group of people walking down a city street], [遗漏 bus],
      [17], [a tray of food that includes rice and vegetables], [a white plate topped with meat and vegetables], [名词变化],
      [19], [a group of people standing around a train station], [a crowd of people standing around a train station], [无重复],
      [20], [a train station with a train going through the station], [a train parked in a train station next to a loading platform], [状态更准],
      [21], [a street sign on a pole on a street], [a street sign that is on the side of a road], [消除重复],
      [23], [a small white and orange cat sitting on a table], [a small brown and white cat sitting on top of a table], [颜色更准],
      [24], [a man and a woman are holding a guitar], [a man holding a guitar and a guitar on top of a table], [新增重复],
      [25], [a man riding a white horse down a street], [a man riding a white horse down a street], [无变化],
      [26], [a cat sitting in a car looking out the window], [a cat sitting in a car looking out the window], [无变化],
      [27], [a city street with a bus and a car driving down it], [a city street filled with lots of traffic], [遗漏 bus],
      [28], [a bunch of plants that are in a tree], [a bunch of unripe bananas hanging from a tree], [误判香蕉],
      [29], [a man sitting at a desk with a laptop computer], [a man sitting in front of a laptop computer], [无重复],
      [30], [a man and a woman are standing next to each other], [a couple of men standing next to each other], [性别纠正],
      [31], [a group of people standing around a bus], [a group of people standing next to a bus], [无重复],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [全部 21 张自摄测试图上 LSTM 贪心解码与束搜索 k = 3 输出逐图并列],
) <tab:beam-own>

自摄测试集中的重复句由 4 句减少至 2 句。2、9、21 号图的重复消失，但 9 号图又出现了参考句中没有的遥控器。20 号图的列车状态由 going through 改为 parked，更符合画面，但两句都重复了 train station。16、27 号图的束搜索结果遗漏了 bus，24 号图又新增了 a guitar and a guitar 的重复。可见，重复率下降并不保证描述更符合画面。

== 手写循环单元与时间反向传播梯度核对

用张量运算实现单层 tanh RNN 的前向计算和 BPTT，再与 PyTorch 的 nn.RNN 自动求导结果比较。批大小为 4，序列长度为 12，输入和隐状态维度分别为 8 和 16。令总损失 $L = sum_(t=1)^T u_t^top h_t$，其中 $u_t$ 为各步给定的随机权重。记 $d_t$ 为损失对 tanh 激活前输入的梯度，从 $d_(T+1)=0$ 开始逆序计算。

$ d_t = (u_t + W_(h h)^top d_(t+1)) dot.o (1 - h_t^2) $

$ (partial L) / (partial W_(i h)) = sum_(t=1)^T d_t x_t^top, quad (partial L) / (partial W_(h h)) = sum_(t=1)^T d_t h_(t-1)^top $

同一组权重在每个时间步重复使用，因此参数梯度要累加所有时间步的贡献。除比较前向输出和各项梯度外，还对部分循环权重做双精度中心差分检查。

#figure(
  block(text(size: 10pt)[
    #table(
      columns: (auto, auto, auto),
      align: (left, right, right),
      stroke: none,
      inset: (x: 8pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      [核对张量], [float64 最大绝对误差], [float32 最大绝对误差],
      table.hline(stroke: 0.5pt),
      [各步隐藏状态 h_t], [1.665e-16], [1.490e-07],
      [输入权重梯度 dW_ih], [6.217e-15], [2.861e-06],
      [循环权重梯度 dW_hh], [1.887e-15], [1.669e-06],
      [输入偏置梯度 db_ih], [3.553e-15], [9.537e-07],
      [循环偏置梯度 db_hh], [3.553e-15], [2.861e-06],
      [输入序列梯度 dx], [3.331e-16], [2.384e-07],
      [初始隐状态梯度 dh_0], [1.110e-16], [1.192e-07],
      [中心差分数值梯度核对 W_hh], [3.364e-09], [—],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [手写普通 tanh RNN 前向隐状态及 BPTT 梯度与 PyTorch 框架结果的最大绝对误差],
) <tab:bptt-verify>

与自动求导相比，双精度和单精度下的最大绝对误差分别为 6.217e-15 和 2.861e-06。中心差分的最大绝对误差为 3.364e-09。这些结果支持手写递推在本组输入上的正确性。

#pagebreak(weak: true)
== 空间注意力机制引入与注意力图可视化

从原有训练、验证和测试划分中分别抽取 8,000、1,000 和 1,000 张图像，随机种子为 42。训练子集和验证子集分别有 40,016 和 5,002 条描述。两组共用原训练集词表、冻结的 ResNet50 空间特征和 8 轮训练预算。基线将 7×7 网格上的特征取平均。注意力模型在每一步根据上一隐状态计算 49 个位置的加性注意力权重，将加权特征经门控后与词嵌入拼接，输入 LSTMCell。

下图展示空间注意力模型的结构及每个时间步的上下文计算过程。

#figure(
  image("figures/spatial_attention_lstm_architecture.svg", width: 72%),
  caption: [带 Bahdanau 空间注意力的 LSTM 图像描述解码器网络结构示意],
) <fig:spatial-attn-arch>

#figure(
  block(breakable: true, text(size: 8.6pt)[
    #table(
      columns: (auto, auto, auto, auto, auto, auto, auto),
      align: (left, center, center, center, center, center, center),
      stroke: none,
      inset: (x: 3.5pt, y: 3.5pt),
      table.hline(stroke: 0.8pt),
      [子集对照模型], [参数量], [最佳轮次], [最佳验证损失], [每轮耗时], [单图耗时], [测试 BLEU-1 / 4],
      table.hline(stroke: 0.5pt),
      [LSTM 无注意力], [15,939,148], [5], [2.8280], [11.23 s], [5.480 ms], [66.34% / 22.63%],
      [LSTM 空间注意力], [21,840,205], [5], [2.8682], [39.85 s], [7.209 ms], [66.10% / 23.78%],
      table.hline(stroke: 0.8pt),
    )
  ]),
  caption: [MS COCO 8,000 张训练子集上有无空间注意力机制的 LSTM 对照结果],
) <tab:attn-coco>

两组均在第 5 轮取得最低验证损失。加入空间注意力后，测试集 BLEU-2 从 47.97% 升至 48.43%，BLEU-3 从 33.16% 升至 34.28%，BLEU-4 提高 1.15 个百分点。与此同时，BLEU-1 下降 0.24 个百分点，验证损失上升 0.0402。模型增加了 5,901,057 个参数，每轮耗时约为基线的 3.55 倍。该对照同时改变了参数量、上下文输入和门控方式，无法单独估计空间加权的贡献。

#figure(
  image("figures/attention_training_curves.png", width: 85%),
  caption: [MS COCO 8,000 张子集上有无空间注意力 LSTM 的验证损失与测试 BLEU 对比],
) <fig:attn-curves>

在 21 张自摄测试照片上，加入注意力后，BLEU-1 从 31.01% 升至 37.28%，BLEU-2 从 17.64% 升至 24.55%，BLEU-3 从 8.19% 升至 13.72%。两组 BLEU-4 保留两位小数均为 0.00%。这些结果仅用于比较子集训练的两个模型。

15 号图中，注意力模型生成了 two trains，补充了基线遗漏的数量。13 号图中，描述从“切蛋糕”变为“一人坐在桌旁，面前有三明治”，但 sandwich 与参考句的 flatbread 仍有差别。下图将生成各词时的空间权重放大后叠加在原图上。

#figure(
  image("figures/attention_overlays.png", width: 93%),
  caption: [自摄测试照片生成关键实词时的空间注意力热力图叠加可视化],
) <fig:attn-overlays>

将热力图与生成句对照，可以区分主体识别和动作判断中的不同错误。

（1）27.jpg 中，基线只提到街道和汽车，注意力模型生成了 bus，对应热区覆盖车头附近。不过，模型还生成了 driving，与参考句中车辆停靠的状态不符。

（2）11.jpg 中，模型生成了画面中没有的滑板。23.jpg 中，尽管高权重区域与动物轮廓重合，模型仍把兔子认成猫。热力图展示了生成词元时各区域的相对权重，无法单凭它确定误判原因。

#set page(background: none)
#heading(level: 1, numbering: none)[附录 A：复现材料与代码说明]

#heading(level: 2, numbering: none)[A.1 提交目录与代码文件结构]

实验 2 全部工程文件位于 experiment2/ 目录下，具体模块划分如下：

（1）experiment2/code/models.py：普通 tanh RNN 与 LSTM 图像描述解码器实现及统一贪心解码接口。

（2）experiment2/code/resnet_encoder.py 与 extract_features.py：冻结 ResNet50 IMAGENET1K_V2 特征提取器与 FP16 分片缓存脚本。

（3）experiment2/code/prepare_captions.py：MS COCO 2017 子集无重叠划分、防泄露词表构建与张量打包脚本。

（4）experiment2/code/train_captioner.py：支持 AMP 混合精度、断点续训与梯度裁剪的双解码器训练脚本。

（5）experiment2/code/evaluate_captioner.py：公开测试集 5,000 张图像语料级 BLEU-1 至 BLEU-4 与长度分桶评估及绘图脚本。

（6）experiment2/code/eval_own_and_beam.py：31 张自摄照片特征提取、双模型评估以及 LSTM 贪心解码与束搜索 k = 3 对比脚本。

（7）experiment2/code/manual_rnn_bptt.py：纯张量手写普通 tanh RNN 前向展开、BPTT 梯度核对与已训练权重梯度范数随长度变化实测脚本。

（8）experiment2/code/attention_experiment.py：8,000 张子集 7×7 空间特征提取、有无空间注意力 LSTM 公平训练评估与注意力热力图叠加脚本。

（9）experiment2/result/：保存模型权重 checkpoints/、划分产物 data/、特征缓存 features/、训练日志 logs/、可视化图表 figures/ 以及 evaluation_results.json、own_and_beam_results.json、manual_bptt_results.json 和 attention_results.json 等全部定量结果文件。

（10）experiment2/report/：保存本 Typst 源码文件 课程实验报告.typ、编译输出 PDF 与全部矢量及位图插图。

#pagebreak(weak: true)
#heading(level: 2, numbering: none)[A.2 环境依赖与代码复现说明]

本实验在 Windows 11 系统下使用 Miniconda 环境 pytorch_learning 执行，核心依赖版本为 Python 3.13.5、PyTorch 2.15.0+cu132、Torchvision 0.29.2+cu132、pycocoevalcap 1.2、Matplotlib 与 Pillow，GPU 设备为 NVIDIA GeForce RTX 4060 Laptop GPU。按以下顺序在 experiment2/code/ 目录下运行对应脚本可重新训练并评估模型。运行时间会随硬件和系统负载变化。

（1）运行 prepare_captions.py 生成数据集划分与词表，再运行 run_all_features.py 提取并缓存 ResNet50 FP16 特征。

（2）运行 `python train_captioner.py --model rnn` 训练 RNN，再将参数改为 `--model lstm` 训练 LSTM，各训练 20 轮。

（3）执行 evaluate_captioner.py 生成公开测试集评估结果与学习对比曲线。

（4）执行 eval_own_and_beam.py 完成 31 张自摄照片推理与束搜索 k = 3 对比。

（5）执行 manual_rnn_bptt.py 核对手写 BPTT 梯度误差并绘制梯度范数曲线。

（6）执行 attention_experiment.py 完成空间注意力对照训练、自摄测试与热力图可视化。

（7）在 experiment2/report/ 目录下执行 typst compile 课程实验报告.typ 生成最终 PDF 报告。

#heading(level: 1, numbering: none)[附录 B：自摄照片、预测结果与人工参考描述]

#block[
  #set text(size: 9.5pt)
  #set par(first-line-indent: 0pt, leading: 0.4em)
  每张照片列出 5 条人工参考描述和 3 种解码结果，束搜索的束宽为 3。21 张测试照片另列子集训练的两种 LSTM 的预测，分别对应无注意力基线和空间注意力模型。
]

#{
  let data = json("figures/own_captions.json")
  let imgs = data.images
  let anns = data.annotations
  let predictions = json("figures/own_predictions.json")

  let render-card(img, img-h) = {
    let caps = anns.filter(a => a.image_id == img.id).map(a => a.caption)
    let pred = predictions.at(img.file_name)
    assert(pred.image_id == img.id and caps.len() == 5)
    let test = pred.split == "test"
    let outputs = (
      ("RNN 贪心", pred.rnn_greedy),
      ("LSTM 贪心", pred.lstm_greedy),
      ("LSTM 束搜索", pred.lstm_beam3),
    )
    if test {
      outputs += (
        ("无注意力", pred.no_attn_caption),
        ("空间注意力", pred.spatial_attn_caption),
      )
    }
    block(
      width: 100%,
      stroke: 0.45pt + rgb("#d0d7de"),
      radius: 2pt,
      inset: 5pt,
      fill: white,
      breakable: false,
    )[
      #set par(first-line-indent: 0pt, justify: false, leading: 0.24em, spacing: 0.1em)
      #set text(size: 8pt, top-edge: 0.78em, bottom-edge: -0.16em, fill: rgb("#24292f"))
      #box(width: 100%, height: img-h, fill: rgb("#f6f8fa"))[
        #align(center + horizon)[
          #image("figures/own_thumbs/" + img.file_name, height: img-h, width: 100%, fit: "contain")
        ]
      ]
      #v(3pt)
      #text(size: 9pt, weight: "bold", fill: rgb("#1f2328"))[
        #img.file_name #text(weight: "regular", fill: rgb("#57606a"))[ | #if test [测试集] else [验证集] | #img.category | #img.difficulty]
      ]
      #v(4pt)
      #text(font: "SimHei", size: 8.5pt)[预测结果]
      #v(2pt)
      #grid(
        columns: (50pt, 1fr), column-gutter: 3pt, row-gutter: 2pt,
        ..outputs.map(pair => (
          text(size: 7.6pt, fill: rgb("#57606a"), pair.first()),
          pair.last(),
        )).flatten()
      )
      #v(4pt)
      #text(font: "SimHei", size: 8.5pt)[真值（人工参考描述）]
      #v(2pt)
      #grid(
        columns: (8pt, 1fr), column-gutter: 2pt, row-gutter: 1.6pt,
        ..caps.enumerate().map(((idx, cap)) => (strong(str(idx + 1) + "."), cap)).flatten()
      )
    ]
  }

  let page-size = 4
  let total-pages = calc.ceil(imgs.len() / page-size)
  for p in range(total-pages) {
    let start = p * page-size
    let end = calc.min(start + page-size, imgs.len())
    let chunk = imgs.slice(start, end)
    let img-h = if p == 0 { 3.45cm } else { 4.45cm }
    grid(
      columns: (1fr, 1fr),
      column-gutter: 8pt,
      row-gutter: 8pt,
      ..chunk.map(img => render-card(img, img-h))
    )
    if p < total-pages - 1 {
      pagebreak()
    }
  }
}
