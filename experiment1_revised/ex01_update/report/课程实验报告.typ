// 在本目录运行：typst compile 课程实验报告.typ
// 在 info 中填写封面信息，然后替换正文中的填写提示。
#let info = (
  title: "作业1：基于 CNN 实现手写汉字图像分类",
  english-title: "Handwritten Chinese Character Image Classification with CNNs ",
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


本实验旨在研究卷积神经网络在手写汉字图像识别任务中的应用，通过构建不同结构的 CNN 模型，实现对手写汉字的自动分类与识别，并分析不同网络结构及训练策略对模型性能的影响。具体工作如下：

（1）实现手写汉字图像的自动分类识别。 基于 CASIA-HWDB1.1 公开手写汉字数据集，选取 20 个常用汉字类别，完成数据解析、筛选、预处理及数据集构建，利用 PyTorch 搭建卷积神经网络，实现对单个手写汉字图像的自动分类。

（2）研究不同 CNN 网络结构对识别性能的影响。分别设计普通卷积神经网络、小型残差网络和深度可分离卷积网络，在相同数据集及训练条件下开展对比实验，从分类准确率、模型参数量、训练时间和推理速度等方面分析不同网络结构的性能特点，研究网络结构设计与识别效果之间的关系。

（3）分析不同归一化方法对模型训练的影响。通过对比 Batch Normalization 和 Layer Normalization 在不同批大小条件下的训练表现，研究不同归一化方法对模型收敛速度、分类准确率及训练稳定性的影响，分析归一化方法对 Batch Size 变化的敏感程度。

（4）构建完整的手写汉字检测与识别系统。 将字符区域检测、图像裁剪及 CNN 分类模型相结合，实现从整页手写汉字图像中自动定位字符区域并识别汉字类别。通过自行书写和标注的手写页面，对字符检测和分类识别效果进行测试，分析模型在实际手写场景中的适应能力及存在的问题。

== 实验流程

// ［在此处插入实验流程图。］

#figure(image("figures/experiment_flow.svg",width:78%),caption:"手写汉字识别实验流程图")

= 实验数据与可视化

== 公开数据集介绍与可视化

本实验采用中国科学院自动化研究所发布的 CASIA-HWDB1.1 离线手写单字数据集。实验保留全部 3,926 个类别，其中包括 3,755 个汉字和 171 个数字、字母及其他符号类别。300 名书写者共提供 1,172,907 张灰度单字图像。

为检验模型对不同书写风格的适应能力，实验按书写者划分数据。从官方训练集的 240 名书写者中随机抽取 36 人作为验证集，其余 204 人用于训练。测试集的 60 名书写者单独保留。三个子集均覆盖全部类别。

#figure(
  table(
    columns: (1fr, 1fr, 1.2fr, 1.4fr),
    align: center, stroke: none, inset: (y: 5pt),
    table.hline(stroke: 0.8pt),
    table.header([数据划分], [书写者人数], [样本数], [每类样本数范围]),
    table.hline(stroke: 0.5pt),
    [训练集], [204], [797,893], [183 至 205],
    [验证集], [36], [140,786], [32 至 37],
    [测试集], [60], [234,228], [52 至 61],
    table.hline(stroke: 0.8pt),
  ),
  caption: [CASIA-HWDB1.1 全类别数据集划分],
) <tab:public-dataset>

程序扫描 GNT 文件，记录每个样本的类别编码、图像宽高和像素起始位置，训练时按索引读取灰度图像。预处理时保持字形的宽高比，将图像缩放后居中放入 64 × 64 的白色画布。仅对训练样本施加随机仿射变换，旋转角度为 ±8°，水平和垂直平移量均不超过相应边长的 5%，缩放倍数为 0.95 至 1.05。最后将灰度值归一化到 $[-1, 1]$，得到尺寸为 1 × 64 × 64 的单通道输入张量。

#figure(
  image("figures/casia_full_samples.png", width: 86%),
  caption: [训练集中的单字样本示例],
) <fig:casia-samples>




== 自写验证集与测试集

为考察模型在连续书写场景下的识别效果，实验分别抄写两页文字，一页作为验证集，一页作为测试集。其中，个人手写验证集的作用是为了在模型训练过程中，监测模型对个人笔迹的泛化能力并参与最优模型的选择。测试集的作用则是为了评估模型在个人笔迹的识别和泛化能力，并最后测试一个完整的手写汉字识别系统的性能。

按行核对转写文本与手写内容，为每个字标注矩形框和类别，再按框裁剪并按类别保存单字图像。裁剪后的图像与公开验证集采用相同的灰度转换、等比例缩放、居中填充和归一化操作，不进行随机增强。

#figure({
  let samples = (
    ("铁", "row03_id044", "r01_c02"),
    ("路", "row12_id262", "r02_c13"),
    ("运", "row03_id046", "r02_c08"),
    ("输", "row12_id264", "r02_c20"),
    ("车", "row05_id104", "r02_c14"),
    ("站", "row02_id041", "r02_c15"),
  )
  let crops(split, idx) = samples.map(s => image(
    "../dataset/handwritten/" + split + "/characters/" + s.first() + "/" + s.first() + "_001_" + s.at(idx) + ".png",
    width: 1.8cm, height: 1.8cm, fit: "contain",
  ))
  set text(size: 10.5pt)
  grid(
    columns: (auto,) + (1.8cm,) * 6, gutter: 8pt, align: center + horizon,
    [], ..samples.map(s => s.first()),
    [验证集], ..crops("validation", 1),
    [测试集], ..crops("test", 2),
  )
}, caption: [自写验证集与测试集中同一汉字的分割样本]) <fig:handwritten-samples>

将单字标签与公开训练集的类别表逐一匹配后，验证页的 391 个字均可参与评估。测试页有 1 个字标注为“昕”，超出了模型的类别范围。实验保留该字的原始标注，计算测试准确率时仅统计其余 302 个样本。

#figure(
  table(
    columns: (1fr, 1fr, 1fr, 1fr, 1.2fr),
    align: center, stroke: none, inset: (y: 5pt),
    table.hline(stroke: 0.8pt),
    table.header([数据划分], [标注字数], [标注类别数], [评估字数], [评估类别数]),
    table.hline(stroke: 0.5pt),
    [自写验证集], [391], [208], [391], [208],
    [自写测试集], [303], [172], [302], [171],
    table.hline(stroke: 0.8pt),
  ),
  caption: [自写样本标注与实际评估数量],
) <tab:handwritten-dataset>

自写样本不参与模型参数更新。每轮训练结束后，取公开验证集和自写验证集单字准确率的算术平均值作为模型选择依据。两个验证集各占 50%。

= 实验模型设计与模型性能分析

== 实验参数设置

为比较网络结构对单字识别性能的影响，BasicCNN、SmallResNet 和 DS-CNN 采用相同的书写者划分、图像预处理方法和训练参数。训练时打乱公开训练集的样本顺序，并进行随机仿射变换增强。

#figure(
  table(
    columns: (1fr, 1.65fr, 1.85fr),
    align: center, stroke: none, inset: (x: 3pt, y: 5pt),
    table.hline(stroke: 0.8pt),
    table.header([参数类别], [参数名称], [统一设置]),
    table.hline(stroke: 0.5pt),
    [输入与输出], [单字张量尺寸 / 类别数], [1 × 64 × 64 / 3,926],
    [训练规模], [批大小 / 计划训练轮数], [128 / 50 轮],
    [参数优化], [优化器 / 权重衰减系数], [AdamW / $10^(-4)$],
    [学习率], [初始值 / 最小值], [$10^(-3)$ / $10^(-5)$],
    [学习率调度], [调度方法 / 退火周期], [余弦退火 / 50 轮],
    [损失函数], [分类损失], [多类别交叉熵],
    [正则化], [分类层前的 Dropout 概率], [0.2],
    table.hline(stroke: 0.8pt),
  ),
  caption: [三种卷积神经网络的统一训练参数],
) <tab:training-settings>

每个批次的单字图像经网络前向传播后，得到各样本在 3,926 个类别上的预测分数。以真实类别为监督信号，计算批次内样本的平均交叉熵损失，通过反向传播求出梯度，再由 AdamW 更新模型参数。每轮结束后，余弦退火调度器更新一次学习率，使训练后期的参数调整幅度逐渐减小。

每轮训练结束后，将模型切换至评估模式，关闭 Dropout，分别计算公开验证集和自写验证集的单字识别准确率。两项准确率的平均值超过该网络此前的最高得分时，保存当前权重。三种网络均按此规则选出各自的最佳权重，再比较各网络的最高得分，选取其中得分最高的模型在公开测试集和自写测试集上进行最终评估。

#figure(
  {
    set text(size: 10.5pt)
    table(
      columns: (0.8fr, 1.7fr, 1.9fr),
      align: center + horizon, stroke: none, inset: (x: 2pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([项目], [远端服务器], [本地计算机]),
      table.hline(stroke: 0.5pt),
      [实验任务], [三种 CNN 训练], [手写卷积验证及 HOG-MLP 实验],
      [处理器], [AMD EPYC 9655], [Intel Core i7-14650HX],
      [实验用显卡], [ RTX 4090（48 GiB）], [RTX 4060 Laptop GPU（8 GiB）],
      [操作系统], [Ubuntu 22.04.5 LTS], [Windows 11],
      [Python], [3.11.16], [3.13.5],
      [PyTorch], [2.5.1+cu124], [2.15.0+cu132],
      [torchvision], [0.20.1+cu124], [0.29.2+cu132],
      [主要依赖库], [NumPy 1.23.5、Pillow 12.3.0], [NumPy 2.5.4、Pillow 13.0.0],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [远端训练与本地实验的复现环境],
) <tab:training-environment>

== 基础卷积神经网络（BasicCNN）

=== 模型设计

卷积神经网络通过局部连接提取笔画的边缘和转折特征，并通过权值共享，使同一卷积核能够在图像的不同位置检测相似的笔画。本实验以 BasicCNN 作为基础分类模型，其结构如 @fig:basiccnn 所示。网络由特征提取主干和分类头两部分组成，输入为 1 × 64 × 64 的单通道灰度图像，输出为 3,926 个类别的预测得分，共有 793,334 个可训练参数。

#figure(
  image("figures/basiccnn.svg", width: 100%),
  caption: [BasicCNN 网络结构。],
) <fig:basiccnn>

#figure(
  {
    set text(size: 10pt)
    table(
      columns: (1fr, 1.95fr, 1.12fr, 1fr),
      align: center + horizon, stroke: none, inset: (x: 2pt, y: 3pt),
      table.hline(stroke: 0.8pt),
      table.header([模块], [主要配置], [输出尺寸], [可训练参数量]),
      table.hline(stroke: 0.5pt),
      [输入层], [单通道灰度图], [1 × 64 × 64], [0],
      [卷积块 1], [通道 1 → 32 → 32，最大池化], [32 × 32 × 32], [9,632],
      [卷积块 2], [通道 32 → 64 → 64，最大池化], [64 × 16 × 16], [55,552],
      [卷积块 3], [通道 64 → 128 → 128，最大池化], [128 × 8 × 8], [221,696],
      [全局平均池化], [每通道取均值], [128 × 1 × 1], [0],
      [展平与失活], [Flatten、Dropout（0.2）], [128], [0],
      [全连接层], [128 → 3,926，含偏置], [3,926], [506,454],
      table.hline(stroke: 0.5pt),
      [合计], [—], [—], [793,334],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [BasicCNN 各模块配置与参数量],
) <tab:basiccnn-modules>

如 @tab:basiccnn-modules 所示，特征提取主干由三个卷积块组成。每个卷积块包含两层无偏置的 3 × 3 卷积，步长和填充均为 1，每层卷积后依次进行批归一化和 ReLU 激活。两层卷积的感受野与单层 5 × 5 卷积相同，并多引入一次非线性变换。

每个卷积块末端采用步长为 2 的 2 × 2 最大池化，将特征图的宽、高各减半。随着感受野扩大，网络可将局部笔画组合成相交、包围等结构特征。

分类头通过全局平均池化将每个通道的 8 × 8 个响应值压缩为一个均值。与直接展平相比，全连接层的输入由 8,192 维降至 128 维，参数量由 32,165,718 降至 506,454。训练时，Dropout 以 0.2 的概率将部分特征置零，减弱模型对个别特征的依赖。

=== 实验结果与性能分析

BasicCNN 在远端服务器上共完成 50 轮训练，总耗时约 3,532 秒。训练与验证曲线如 @fig:basic-history 所示。

#figure(
  image("figures/basic_history.svg", width: 100%),
  caption: [BasicCNN 的训练和验证曲线],
) <fig:basic-history>

由 @fig:basic-history 可知，训练损失由第 1 轮的 4.771 持续降至第 50 轮的 0.253，训练准确率由 21.02% 升至 92.93%。在验证集上，公开验证准确率在后期仍缓慢上升至第 50 轮的 95.20%，而自写验证准确率却由第 15 轮的 83.63%（327/391）下降至第 50 轮的 73.40%，表明模型在训练后期逐渐过拟合公开数据集的书写风格，对跨书写者域偏移的泛化能力下降。按照双验证集平均得分选模策略，第 15 轮公开验证准确率（93.43%）与自写验证准确率（83.63%）的平均得分达到最高值 88.53%，因此选取第 15 轮权重作为最终测试模型。

采用第 15 轮权重在公开测试集与自写测试集上的评估结果如 @tab:basic-results 所示。在 234,228 个公开测试样本上，评估 Top-1 准确率为 91.47%（214,248/234,228），Top-5 为 98.31%，宏平均精确率、召回率与 F1 分别为 91.92%、91.47% 和 91.45%。在 302 个自写测试样本上，Top-1 准确率为 87.09%（263/302），Top-5 准确率达到 97.68%，其中 39 个错例中有 23 个的真实类别位于 Top-2 候选。

#figure(
  {
    set text(size: 10pt)
    table(
      columns: (1.4fr, 0.9fr, 0.9fr, 1fr, 1fr),
      align: center + horizon,
      stroke: none,
      inset: (x: 4pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header([测试集], [样本数], [正确数], [Top-1 准确率], [Top-5 准确率]),
      table.hline(stroke: 0.5pt),
      [公开测试集（远端）], [234,228], [214,248], [91.47%], [—],
      [公开测试集（本机）], [234,228], [214,244], [91.47%], [98.31%],
      [自写测试集], [302], [263], [87.09%], [97.68%],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [BasicCNN 第 15 轮权重的测试结果],
) <tab:basic-results>

为观察网络对字符结构的分层表征能力，选取自写测试集中的“铁、运、站”三个正确识别样本，分别可视化各卷积块池化后平均绝对激活值最高的两个通道，结果如 @fig:basic-feature-top2 所示。第一卷积块输出尺寸为 32 × 32，保留了较清晰的笔画走向与空间位置；第二卷积块输出尺寸为 16 × 16，局部感受野增大，不同汉字的高响应区域开始呈现明显的空间分化；第三卷积块输出尺寸为 8 × 8，空间细节进一步抽象压缩，激活响应更为集中。

#figure(
  image("figures/basic_maps_top2.png", width: 100%),
  caption: [手写样本各卷积块的特征图演化],
) <fig:basic-feature-top2>

在公开测试集误差分析方面，基于本机第 15 轮权重推理结果绘制局部混淆矩阵如 @fig:basic-local-cm 所示。典型误分类集中在笔画高度相似的形近字之间，例如“未”的 59 个样本中有 23 个被误判为“末”，“睛”的 60 个样本中有 28 个被误判为“晴”。此类字符仅在局部横画长度或偏旁细节上存在细微差异，而 BasicCNN 末端采用全局平均池化压缩 8 × 8 空间特征，在一定程度上削弱了细粒度位置判别信息。

#figure(
  image("figures/basic_local_cm.png", width: 62%),
  caption: [公开测试集局部混淆矩阵。行表示真实类别，列表示预测类别],
) <fig:basic-local-cm>

自写测试集上的典型误分类样本及其前两个候选类别如 @fig:remote-basic-errors 所示。在 @fig:remote-basic-errors 的错误案例当中，“一”和符号“-”发生了混淆，这是由于BasicCNN模型对与相似长度的笔画识别能力不足 ; “优”的Top-1被误识别为“仇”，“化”被误识别为“忆”，这是由于字的整体结构相似导致。“升”的Top-1结果被误识别为“开”，这可能是模型判断升的一撇的长度存在问题，导致和"开"发生了混淆。

#figure(
  {
    let cases = (("一", "一_001_r05_c10.png", "-", "="), ("人", "人_002_r05_c04.png", "小", "卜"), ("优", "优_002_r05_c12.png", "仇", "优"), ("出", "出_002_r08_c02.png", "山", "出"), ("化", "化_002_r04_c08.png", "忆", "化"), ("升", "升_001_r09_c21.png", "开", "升"))
    set text(size: 10pt)
    grid(
      columns: 6,
      column-gutter: 6pt,
      row-gutter: 5pt,
      align: center,
      ..cases.map(c => image("../dataset/handwritten/test/characters/" + c.at(0) + "/" + c.at(1), width: 1.4cm, height: 1.4cm, fit: "contain")),
      ..cases.map(c => [真实：#c.at(0)]),
      ..cases.map(c => [Top-1：#c.at(2)]),
      ..cases.map(c => [Top-2：#c.at(3)]),
    )
  },
  caption: [自写测试集误分类样本及前两个候选类别],
) <fig:remote-basic-errors>

=== 手写卷积验证与 HOG 特征对照实验

#block(sticky: true)[（1）手写卷积验证]

在不依赖 PyTorch 自动求导的情况下，基于 NumPy 实现了二维卷积、最大池化及端到端小型 CNN 的前向与反向传播，并在float64下与 PyTorch 自动求导及中心差分数值梯度（步长 $10^(-6)$）逐项核对，结果如 @tab:manual-grad-check 所示。所有算子的前向输出误差均为 0.0，反向梯度与数值梯度的最大绝对误差为 $4.53 times 10^(-9)$。进一步使用与 3.2.2 节完全一致的 BasicCNN 第 15 轮首层卷积权重，在“铁、路、运、输、车、站”六个自写样本上核验，前向输出误差为 0.0，输入梯度与权重梯度的最大绝对误差分别为 $1.78 times 10^(-15)$ 和 $3.41 times 10^(-13)$ ，证明了纯numpy手写算子计算的正确性。

#figure(
  {
    set text(size: 9.5pt)
    table(
      columns: (1.35fr, 1.35fr, 1.3fr, 1.3fr),
      align: center + horizon,
      stroke: none,
      inset: (x: 3pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([核对对象], [验证量], [vs PyTorch 最大误差], [vs 数值梯度最大误差]),
      table.hline(stroke: 0.5pt),
      [ManualConv2d], [前向输出], [0.0], [—],
      [ManualConv2d], [输入梯度 dX / 权重梯度 dW], [4.44e-16 / 7.11e-15], [3.54e-09 / 4.53e-09],
      [ManualConv2d], [偏置梯度 db], [5.33e-15], [—],
      [ManualMaxPool2d], [前向输出 / 输入梯度 dX], [0.0 / 0.0], [— / 5.82e-10],
      [端到端 ManualCNN], [Loss / Logits / dX], [4.00e-14 / 8.88e-16 / 2.43e-17], [—],
      [BasicCNN 首层（第 15 轮）], [前向 / dX / dW], [0.0 / 1.78e-15 / 3.41e-13], [—],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [纯 NumPy 手写算子前向与反向梯度核对结果],
) <tab:manual-grad-check>

#block(sticky: true)[（2）HOG-MLP 与 BasicCNN 性能对比]

为对比传统手工特征与端到端卷积学习的效果，将 64 × 64 灰度图像划分为 8 × 8 像素单元，统计 9 个方向 bin 的梯度直方图（HOG），再按 2 × 2 相邻单元组成重叠块并归一化拼接，得到 1,764 维特征向量。随后接入三层全连接网络（1764 → 256 → 128 → 3,926，参数量 991,958），整体结构如 @fig:hog-mlp 所示。

#figure(
  image("figures/network_architectures/HOG_MLP.svg", width: 100%),
  caption: [HOG-MLP 特征提取与分类网络结构],
) <fig:hog-mlp>

#figure(
  {
    set text(size: 10pt)
    table(
      columns: (1.1fr, 2.6fr, 1.15fr, 1fr),
      align: center + horizon, stroke: none, inset: (x: 2.5pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([模块], [配置], [输出尺寸], [可训练参数量]),
      table.hline(stroke: 0.5pt),
      [输入], [单通道灰度图], [1 × 64 × 64], [0],
      [梯度直方图], [8 × 8 像素/单元；9 个方向 bin], [8 × 8 × 9], [0],
      [块归一化], [2 × 2 单元/块，重叠步长 1；L2-Hys], [7 × 7 × 36], [0],
      [特征向量], [展平 HOG 描述符], [1,764], [0],
      [隐藏层 1], [Linear 1,764 → 256、BN、ReLU、Dropout（0.3）], [256], [452,352],
      [隐藏层 2], [Linear 256 → 128、BN、ReLU、Dropout（0.2）], [128], [33,152],
      [输出层], [Linear 128 → 3,926], [3,926], [506,454],
      table.hline(stroke: 0.5pt),
      [合计], [—], [—], [991,958],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [HOG-MLP 各模块配置与参数量],
) <tab:hog-mlp-modules>

HOG 特征提取与 MLP 各层的具体配置和可训练参数量如 @tab:hog-mlp-modules 所示，其中 HOG 为固定特征提取过程，不含可训练参数。

HOG-MLP 使用相同的数据集划分，同时根据官方验证集和自写验证集的验证结果选择最优模型，批量提取全部数据集 HOG 特征共耗时 22.35 s。以批大小 2,048 训练 50 轮纯 MLP 仅耗时 80.64 s，显著快于 BasicCNN 端到端 50 轮训练。第 49 轮综合验证得分最高（62.17%），将其与 3.2.2 节的 BasicCNN 第 15 轮权重进行统一评估与单字测速，结果如 @tab:hog-performance 所示。

#figure(
  {
    set text(size: 9.5pt)
    table(
      columns: (1.15fr, 0.85fr, 0.95fr, 0.95fr, 1.05fr, 0.95fr),
      align: center + horizon,
      stroke: none,
      inset: (x: 2.5pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header([模型], [参数量], [公开 Top-1 / Top-5], [自写 Top-1 / Top-5], [单字推理均值（ms）], [训练耗时（50 轮）]),
      table.hline(stroke: 0.5pt),
      [HOG-MLP（第 49 轮）], [991,958], [73.95% / 91.47%], [48.68% / 78.15%], [1.160（0.812 + 0.259）], [80.64 s + 22.35 s],
      [BasicCNN（第 15 轮）], [793,334], [91.47% / 98.31%], [87.09% / 97.68%], [0.719], [约 3,532 s],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [HOG-MLP（第 49 轮）与 BasicCNN（第 15 轮）精度与效率综合对比],
) <tab:hog-performance>

由 @tab:hog-performance 可见，HOG-MLP 虽然在训练阶段省去了卷积反向传播而大幅缩短训练时间，但在单字端到端推理阶段却慢于 BasicCNN。精度方面，BasicCNN 以更少的参数量在公开测试集和自写测试集上分别取得比 HOG-MLP 高 17.52 和 38.41 个百分点的 Top-1 准确率。

在 234,228 个公开测试样本中，两者皆对 167,860 例，仅 BasicCNN 正确 46,384 例，仅 HOG-MLP 正确 5,362 例，两者皆错 14,622 例。在 302 个自写测试样本中，两者皆对 139 例，仅 BasicCNN 正确 124 例，仅 HOG-MLP 正确 8 例，两者皆错 31 例。在 HOG-MLP 判错而 BasicCNN 判对的形近汉字中，公开测试集最高频的混淆包括“卵 → 卯”（16 例）、“倒 → 例”（14 例）、“栅 → 棚”（14 例）、“早 → 旱”（13 例）、“鸣 → 呜”（13 例）、“已 → 己”（13 例）、“问 → 间”（12 例）和“竟 → 竞”（12 例）；自写测试集则集中在“运 → 远”（3 例）、“中 → 申”（2 例）、“和 → 稠”（2 例）、“案 → 寨”（2 例）、“间 → 闯”（2 例）和“高 → 离”（2 例）。这表明固定 8 × 8 网格梯度直方图难以刻画细微的局部笔画差别与书写偏移，而端到端卷积网络能够学习更具判别力与平移鲁棒性的层次化字形表征。

== 残差网络（ResNet）

=== 模型设计

传统卷积神经网络通过逐层堆叠非线性变换提取特征，在反向传播时，前层梯度需由后续各层导数连续相乘得到。随着网络层数增加，若链式乘积持续小于 1，梯度会逐层衰减，导致靠近输入的卷积层参数难以有效更新，即梯度消失问题。残差网络（Residual Network，ResNet）通过在卷积主分支之外引入跳跃连接（Shortcut Connection），将直接拟合目标映射 $H(x)$ 转化为拟合残差映射 $F(x) = H(x) - x$，两条分支在激活前逐元素相加得到：

$ z = F(x) + x $

当跳跃分支为恒等映射时，该节点对输入的导数为：

$ frac(partial z, partial x) = I + frac(partial F(x), partial x) $

其中的恒等项 $I$ 为反向传播提供了一条不经残差分支卷积运算的直通路径，使梯度能够同时沿主分支和跳跃分支传播，从而有效缓解梯度衰减；当主分支残差趋近于零时，输入特征也能经跳跃分支直接向后传递。若输入与输出尺寸或通道数不一致，则由下采样投影分支完成维度匹配。

本实验设计的 SmallResNet 整体结构如 @fig:smallresnet 所示，各模块配置与参数量如 @tab:smallresnet-modules 所示。网络输入为 1 × 64 × 64 的单通道灰度图像，先经 Stem 层（3 × 3 卷积、BN、ReLU）提取 32 × 64 × 64 的浅层特征；随后依次经过三个残差阶段，每个阶段包含两个残差块，首个块以步长 2 完成空间下采样与通道扩展，第二个块以步长 1 保持尺寸，三个阶段输出尺寸分别为 32 × 32 × 32、64 × 16 × 16 和 128 × 8 × 8。网络末端采用全局平均池化将特征压缩为 128 维向量，经 Dropout（0.2）和全连接层输出 3,926 类预测得分。模型总参数量为 1,202,294，较 BasicCNN（793,334）增加约 51.5%。

每个残差块的主分支由两层 3 × 3 卷积与批归一化构成，首层 BN 后接 ReLU 激活。当输入与输出维度一致时，跳跃分支直接恒等传递输入；需要下采样时，跳跃分支依次采用 2 × 2 平均池化、1 × 1 卷积与 BN 对齐尺寸和通道数。两分支逐元素相加后再经 ReLU 激活输出，既保留浅层笔画细节，又增强了深层语义特征的表达与优化稳定性。

#figure(
  image("figures/network_architectures/ResNet.svg", width: 100%),
  caption: [SmallResNet 网络结构与残差块],
) <fig:smallresnet>

#show <tab:smallresnet-modules>: set block(breakable: true)
#figure(
  {
    set text(size: 10pt)
    table(
      columns: (1.05fr, 2.6fr, 1.2fr, 1fr),
      align: center + horizon, stroke: none, inset: (x: 2.5pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([模块], [配置], [输出尺寸], [参数量]),
      table.hline(stroke: 0.5pt),
      [输入], [单通道灰度图], [1 × 64 × 64], [0],
      [Stem], [3 × 3 卷积（步长 1）、BN、ReLU], [32 × 64 × 64], [352],
      [残差阶段 1], [残差块 × 2；步长依次为 2、1], [32 × 32 × 32], [38,208],
      [残差阶段 2], [残差块 × 2；步长依次为 2、1], [64 × 16 × 16], [131,712],
      [残差阶段 3], [残差块 × 2；步长依次为 2、1], [128 × 8 × 8], [525,568],
      [分类前处理], [全局平均池化、Flatten、Dropout（0.2）], [128], [0],
      [全连接层], [128 → 3,926，含偏置], [3,926], [506,454],
      table.hline(stroke: 0.5pt),
      [合计], [—], [—], [1,202,294],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [SmallResNet 各模块配置与参数量],
) <tab:smallresnet-modules>



=== 实验结果与性能分析

SmallResNet 完成 50 轮训练，总耗时约 2,964.46 秒（平均 59.29 s/轮），略快于 BasicCNN 的 3,532 秒，训练与验证曲线如 @fig:resnet-history 所示。由 @fig:resnet-history 可见，训练损失由第 1 轮的 3.479 降至第 50 轮的 0.078，训练准确率由 39.36% 迅速攀升至 97.53%，收敛速度和拟合能力均明显强于 BasicCNN。在验证集上，公开验证准确率持续提升至第 50 轮的 96.72%，而自写验证准确率在第 21 轮达到 84.14%（329/391）后逐步下降至第 50 轮的 62.15%。这一趋势说明容量更大的残差网络在后期对公开数据集书写风格产生了更显著的过拟合，跨书写者域偏移更加突出。按照双验证集平均得分选模策略，第 21 轮综合得分达到最高值 90.08%（公开验证集 96.02%、自写验证集 84.14%），较 BasicCNN 最佳综合得分（88.53%）提高 1.55 个百分点，因此选取第 21 轮权重用于测试。

#figure(
  image("figures/resnet_history.svg", width: 100%),
  caption: [SmallResNet 的训练和验证曲线],
) <fig:resnet-history>

第 21 轮权重在公开测试集与自写测试集上的评估结果如 @tab:resnet-results 所示。在 234,228 个公开测试样本上，远端原始评估 Top-1 准确率为 94.62%（221,620/234,228）；本机复算得到 Top-1 为 94.62%（221,623/234,228），Top-5 准确率达到 99.16%，宏平均精确率、召回率与 F1 分别为 94.83%、94.62% 和 94.60%。在 302 个自写测试样本上，Top-1 准确率为 88.41%（267/302），Top-5 准确率达到 99.01%，宏平均精确率、召回率与 F1 分别为 92.63%、89.82% 和 90.59%。与 BasicCNN 第 15 轮权重相比，SmallResNet 在公开测试集与自写测试集上的 Top-1 准确率分别提升了 3.15 和 1.32 个百分点，Top-5 准确率分别提升了 0.85 和 1.33 个百分点。

#figure(
  {
    set text(size: 10pt)
    table(
      columns: (1.4fr, 0.9fr, 0.9fr, 1fr, 1fr),
      align: center + horizon,
      stroke: none,
      inset: (x: 4pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header([测试集], [样本数], [正确数], [Top-1 准确率], [Top-5 准确率]),
      table.hline(stroke: 0.5pt),
      [公开测试集（远端）], [234,228], [221,620], [94.62%], [—],
      [公开测试集（本机）], [234,228], [221,623], [94.62%], [99.16%],
      [自写测试集], [302], [267], [88.41%], [99.01%],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [SmallResNet 第 21 轮权重的测试结果],
) <tab:resnet-results>

推理效率方面，在本机上连续执行 1,000 次前向推理，SmallResNet 平均耗时 1.799 ms，中位数为 1.658 ms，95 分位耗时为 3.075 ms，约为 BasicCNN（0.719 ms）的 2.5 倍。这主要是因为六个残差块包含更多卷积与批归一化层，且多分支相加与下采样投影带来了额外的显存读写与算子调度开销。

在形近字区分能力上，SmallResNet 较 BasicCNN 也有明显改善：公开测试集中，“未”误判为“末”由 23/59 降至 14/59，“睛”误判为“晴”由 28/60 降至 15/60。自写测试集的 35 个错例中有 24 个（68.6%）的真实类别位于 Top-2 候选，高于 BasicCNN 的 23/39（59.0%）。典型自写误分类样本如 @fig:remote-resnet-errors 所示，“一 → -”与“公 → ≈”仍属汉字与符号共享输出空间导致的形态混淆，“两 → 丙”“促 → 足”“停 → 淳”“到 → 列”则集中在局部笔画或偏旁相似处，且这些样例的真实类别均排在第二候选，进一步验证了后续整行识别中引入语言上下文重排的必要性。

#figure(
  {
    let cases = (("一", "一_001_r05_c10.png", "-", "一"), ("两", "两_001_r12_c24.png", "丙", "两"), ("促", "促_001_r05_c24.png", "足", "促"), ("停", "停_001_r08_c16.png", "淳", "停"), ("公", "公_001_r11_c11.png", "≈", "公"), ("到", "到_001_r08_c21.png", "列", "到"))
    set text(size: 10pt)
    grid(
      columns: 6,
      column-gutter: 6pt,
      row-gutter: 5pt,
      align: center,
      ..cases.map(c => image("../dataset/handwritten/test/characters/" + c.at(0) + "/" + c.at(1), width: 1.4cm, height: 1.4cm, fit: "contain")),
      ..cases.map(c => [真实：#c.at(0)]),
      ..cases.map(c => [Top-1：#c.at(2)]),
      ..cases.map(c => [Top-2：#c.at(3)]),
    )
  },
  caption: [SmallResNet 自写测试集典型误分类样本及前两个候选类别],
) <fig:remote-resnet-errors>

== 深度可分离卷积神经网络（DS-CNN）

=== 模型设计

深度可分离卷积神经网络（Depthwise Separable CNN，DS-CNN）的核心思想是将标准卷积同时执行的“空间特征提取”与“跨通道信息融合”拆解为两个轻量步骤：先对每个通道独立执行逐通道深度卷积（Depthwise Conv，3 × 3，分组数等于通道数）以捕获局部笔画形状，再通过逐点卷积（Pointwise Conv，1 × 1）在各像素位置上对所有通道做线性组合，从而完成跨通道语义融合。对于输入与输出通道数均为 $C$ 的卷积层，标准 3 × 3 卷积的参数量为 $9 C^2$，而深度卷积加逐点卷积的参数量仅为 $9 C + C^2$，两者之比为：

$ frac(9 C + C^2, 9 C^2) = frac(1, C) + frac(1, 9) $

当通道数 $C = 128$ 时，深度可分离卷积仅需标准 3 × 3 卷积约 11.9% 的参数（压缩约 8.4 倍），在剔除大量冗余交叉核参数的同时完整保留了空间感知与通道交互能力。

与前述几种模型相比，DS-CNN 的结构差异主要体现在三个方面：第一，相较于基于固定 8 × 8 网格直方图且缺乏空间权值共享的 HOG-MLP（991,958 参数），DS-CNN 通过可学习的卷积核实现端到端特征提取，具备更强的平移鲁棒性与字形判别力；第二，相较于每个阶段堆叠两层标准 3 × 3 卷积的 BasicCNN（793,334 参数，其中特征提取主干占 286,880 参数），DS-CNN 将每个卷积块的第二层标准 3 × 3 卷积替换为“深度卷积 + 逐点卷积”，使主干参数量骤降至 117,312，减少约 59.1%；第三，相较于通过多分支残差跳跃连接增强深层表达的 SmallResNet（1,202,294 参数，主干占 695,840 参数），DS-CNN 取消了多分支相加与下采样投影通路，主干结构更简洁、参数量仅为 SmallResNet 主干的 16.9%，显著降低了模型存储与计算开销。

本实验采用的 DS-CNN 整体结构如 @fig:dscnn 所示，各模块配置与参数量如 @tab:dscnn-modules 所示。网络输入为 1 × 64 × 64 的单通道灰度图像，依次经过三个可分离卷积块（输出通道依次为 32、64、128）。每个块内部先经一层无偏置标准 3 × 3 卷积（含 BN 与 ReLU）完成通道扩展与初步空间特征提取，再依次经过一层逐通道 3 × 3 深度卷积（含 BN 与 ReLU）、一层 1 × 1 逐点卷积（含 BN 与 ReLU）以及步长为 2 的 2 × 2 最大池化，将特征图空间尺寸依次压缩至 32 × 32、16 × 16 和 8 × 8。网络末端复用与 BasicCNN 及 SmallResNet 完全相同的分类头（全局平均池化、Flatten、Dropout（0.2）与 128 → 3,926 全连接层），以保证三种 CNN 的对比严格聚焦于特征提取块的结构差异。模型总参数量为 623,766，是四种方案中最轻量的模型。

#figure(
  image("figures/network_architectures/DS_CNN.svg", width: 100%),
  caption: [DS-CNN 网络结构与可分离卷积块示意图],
) <fig:dscnn>

#figure(
  {
    set text(size: 9pt)
    table(
      columns: (0.9fr, 3.15fr, 1.05fr, 0.8fr),
      align: center + horizon, stroke: none, inset: (x: 2pt, y: 2.2pt),
      table.hline(stroke: 0.8pt),
      table.header([模块], [配置], [输出尺寸], [参数量]),
      table.hline(stroke: 0.5pt),
      [输入], [单通道灰度图], [1 × 64 × 64], [0],
      [可分离块 1], [3×3(1→32)、DW 3×3(32)、PW 1×1(32)、BN/ReLU、Pool], [32 × 32 × 32], [1,792],
      [可分离块 2], [3×3(32→64)、DW 3×3(64)、PW 1×1(64)、BN/ReLU、Pool], [64 × 16 × 16], [23,488],
      [可分离块 3], [3×3(64→128)、DW 3×3(128)、PW 1×1(128)、BN/ReLU、Pool], [128 × 8 × 8], [92,032],
      [分类前处理], [全局平均池化、Flatten、Dropout（0.2）], [128], [0],
      [全连接层], [128 → 3,926，含偏置], [3,926], [506,454],
      table.hline(stroke: 0.5pt),
      [合计], [—], [—], [623,766],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [DS-CNN 各模块配置与参数量],
) <tab:dscnn-modules>

=== 实验结果与性能分析

DS-CNN 在服务器上完成 50 轮训练，总耗时约 2,987.90 秒（平均 59.76 s/轮），与 SmallResNet（2,964.46 秒）基本持平，较 BasicCNN（3,532 秒）缩短约 15.4%。训练与验证曲线如 @fig:dscnn-history 所示。由 @fig:dscnn-history 可知，由于参数量更精简，DS-CNN 的初始收敛速度相对温和，训练损失由第 1 轮的 5.125 稳步降至第 50 轮的 0.329，训练准确率由 15.68% 升至 90.92%。但它在跨书写者泛化上表现出明显优势，第 38 轮公开验证准确率达 94.32%、自写验证准确率达到 85.68%（335/391，为三种 CNN 最高），双验证集平均得分达 90.00%，因此选取第 38 轮权重作为最终测试模型。值得注意的是，直至第 50 轮，DS-CNN 的自写验证准确率仍保持在 82.35%，远高于 BasicCNN（73.40%）与 SmallResNet（62.15%），说明深度可分离结构带来的参数正则化效应有效抑制了对公开数据集书写风格的过拟合。

#figure(
  image("figures/dscnn_history.svg", width: 100%),
  caption: [DS-CNN 的训练和验证曲线],
) <fig:dscnn-history>

采用第 38 轮权重在公开测试集与自写测试集上的评估结果如 @tab:dscnn-results 所示。在 234,228 个公开测试样本上，远端原始评估 Top-1 准确率为 92.44%（216,530/234,228）；本机复算得到 Top-1 为 92.44%（216,529/234,228，差异 1 个样本来自浮点计算环境波动），Top-5 准确率为 98.54%，宏平均精确率、召回率与 F1 分别为 92.64%、92.44% 和 92.45%。在 302 个自写测试样本上，DS-CNN 取得 89.74%（271/302）的 Top-1 准确率，为三种 CNN 最高，分别较 BasicCNN（87.09%）和 SmallResNet（88.41%）提升 2.65 和 1.33 个百分点；Top-5 准确率为 97.68%，宏平均精确率、召回率与 F1 分别为 93.13%、90.84% 和 91.30%。

#figure(
  {
    set text(size: 10pt)
    table(
      columns: (1.4fr, 0.9fr, 0.9fr, 1fr, 1fr),
      align: center + horizon,
      stroke: none,
      inset: (x: 4pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header([测试集], [样本数], [正确数], [Top-1 准确率], [Top-5 准确率]),
      table.hline(stroke: 0.5pt),
      [公开测试集（远端）], [234,228], [216,530], [92.44%], [—],
      [公开测试集（本机）], [234,228], [216,529], [92.44%], [98.54%],
      [自写测试集], [302], [271], [89.74%], [97.68%],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [DS-CNN 第 38 轮权重的测试结果],
) <tab:dscnn-results>

推理效率方面，在本机连续执行 1,000 次单字前向推理，DS-CNN 平均耗时 0.878 ms，中位数为 0.828 ms，95 分位耗时为 1.156 ms。其推理速度约为 SmallResNet（1.799 ms）的 2.05 倍，仅略高于 BasicCNN（0.719 ms）0.159 ms，这是由于逐通道卷积与逐点卷积虽然大幅削减了参数量，但引入了额外的算子启动与特征图读写开销。

形近字混淆方面，DS-CNN 在公开测试集中将“未”误判为“末”仅 10/59（低于 BasicCNN 的 23/59 与 SmallResNet 的 14/59），将“睛”误判为“晴”为 16/60（显著低于 BasicCNN 的 28/60，与 SmallResNet 的 15/60 接近）。在自写测试集的 31 个错例中，有 16 个（51.6%）的真实类别位于 Top-2 候选。典型自写错例如 @fig:remote-dscnn-errors 所示，“中 → 巾”“优 → 伏”“化 → 压”的真实类别均位列第二候选，而“人 → 入”“代 → 付”“力 → 为”则反映了连笔简化或局部笔画形态接近导致的判别困难。

#figure(
  {
    let cases = (("中", "中_001_r07_c22.png", "巾", "中"), ("优", "优_001_r03_c15.png", "伏", "优"), ("化", "化_001_r03_c16.png", "压", "化"), ("人", "人_002_r05_c04.png", "入", "↖"), ("代", "代_001_r04_c07.png", "付", "戊"), ("力", "力_001_r03_c20.png", "为", "办"))
    set text(size: 10pt)
    grid(
      columns: 6,
      column-gutter: 6pt,
      row-gutter: 5pt,
      align: center,
      ..cases.map(c => image("../dataset/handwritten/test/characters/" + c.at(0) + "/" + c.at(1), width: 1.4cm, height: 1.4cm, fit: "contain")),
      ..cases.map(c => [真实：#c.at(0)]),
      ..cases.map(c => [Top-1：#c.at(2)]),
      ..cases.map(c => [Top-2：#c.at(3)]),
    )
  },
  caption: [DS-CNN 自写测试集典型误分类样本及前两个候选类别],
) <fig:remote-dscnn-errors>

== 三种模型性能对比分析

在相同数据集划分（训练集 797,893、公开验证集 140,786、自写验证集 391、公开测试集 234,228、自写测试集 302）、相同输入尺寸（1 × 64 × 64）与相同双验证集平均得分选模规则下，三种卷积神经网络及作为对照的 HOG-MLP 汇总对比见 @tab:all-models-summary，三种 CNN 的精度与单字推理耗时可视化对比见 @fig:model-comparison。

#figure(
  {
    set text(size: 8.8pt)
    table(
      columns: (1.15fr, 0.8fr, 0.65fr, 0.9fr, 0.85fr, 0.85fr, 0.9fr, 0.8fr),
      align: center + horizon,
      stroke: none,
      inset: (x: 2pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([模型], [参数量], [最佳轮次], [训练耗时（50轮）], [推理均值（ms）], [公开 Top-1 / Top-5], [自写 Top-1 / Top-5], [综合验证得分]),
      table.hline(stroke: 0.5pt),
      [HOG-MLP], [991,958], [49], [80.64 s + 22.35 s], [1.160], [73.95% / 91.47%], [48.68% / 78.15%], [62.17%],
      [BasicCNN], [793,334], [15], [3,532 s], [0.719], [91.47% / 98.31%], [87.09% / 97.68%], [88.53%],
      [SmallResNet], [1,202,294], [21], [2,964 s], [1.799], [94.62% / 99.16%], [88.41% / 99.01%], [90.08%],
      [DS-CNN], [623,766], [38], [2,988 s], [0.878], [92.44% / 98.54%], [89.74% / 97.68%], [90.00%],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [各模型参数量、效率与测试集精度汇总对比],
) <tab:all-models-summary>

#figure(
  image("figures/model_comparison.svg", width: 96%),
  caption: [三种 CNN 的公开/自写测试集 Top-1 准确率与单字推理耗时对比],
) <fig:model-comparison>

综合 @tab:all-models-summary 与 @fig:model-comparison 可以得出三点结论：第一，在识别精度与领域泛化上，SmallResNet 在规模较大的公开测试集上表现最优（Top-1 94.62%、Top-5 99.16%），体现了残差跳跃连接对复杂多书写者分布的强大拟合能力；而参数量最小的 DS-CNN 在跨书写者的自写测试集上反而取得了最高 Top-1（89.74%），且训练至第 50 轮时自写验证准确率仍保持 82.35%，说明轻量化结构具有更强的隐式正则化效果。第二，在效率与部署开销上，DS-CNN 仅用 SmallResNet 51.9% 的参数量（623,766 vs 1,202,294）实现了约 2.05 倍的推理加速（0.878 ms vs 1.799 ms），BasicCNN 推理最快（0.719 ms）但准确率相对最低，三者在精度与速度之间形成了清晰的帕累托权衡。第三，对比传统特征方案，三种端到端 CNN 均大幅优于 HOG-MLP，验证了卷积表征在手写汉字细粒度笔画辨识上的显著优势。

== 模型迁移与微调分析

前述三种 CNN 均在 CASIA 公开数据分布上训练得到，直接应用于个人手写页时存在明显的书写风格域偏移。为检验少量目标书写者样本对模型自适应能力的提升，并量化微调带来的源域遗忘效应，本节严格使用自写验证集（391 个字符）作为微调数据，在完全独立的自写测试集（302 个字符）上评估域适应增益，同时在固定随机种子抽取的 10,000 个公开测试集样本（CASIA-10k）上监测源域性能变化。实验在本地4060GPU上针对三种最佳预训练权重分别比较三种策略：（1）Zero-shot（不微调）；（2）Head-only 微调（冻结特征提取主干及 BN 统计量，仅微调分类头，AdamW 学习率 5×10⁻⁴，15 轮）；（3）全参数微调（解冻全部参数，AdamW 学习率 1×10⁻⁴，15 轮）。结果如 @tab:finetune-results 所示。

#figure(
  {
    set text(size: 9.5pt)
    table(
      columns: (1.05fr, 1.05fr, 1fr, 1.05fr, 1fr),
      align: center + horizon,
      stroke: none,
      inset: (x: 3pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([模型], [微调策略], [自写测试集 Top-1], [相对 Zero-shot 变化], [CASIA-10k Top-1（遗忘量）]),
      table.hline(stroke: 0.5pt),
      [BasicCNN], [Zero-shot], [87.09%], [—], [91.14%（—）],
      [BasicCNN], [仅微调分类头], [89.74%], [+2.65%], [90.01%（−1.13%）],
      [BasicCNN], [全参数微调], [96.69%], [+9.60%], [86.86%（−4.28%）],
      table.hline(stroke: 0.5pt),
      [SmallResNet], [Zero-shot], [88.41%], [—], [94.51%（—）],
      [SmallResNet], [仅微调分类头], [90.07%], [+1.66%], [94.31%（−0.20%）],
      [SmallResNet], [全参数微调], [97.68%], [+9.27%], [92.32%（−2.19%）],
      table.hline(stroke: 0.5pt),
      [DS-CNN], [Zero-shot], [89.74%], [—], [92.20%（—）],
      [DS-CNN], [仅微调分类头], [90.07%], [+0.33%], [91.67%（−0.53%）],
      [DS-CNN], [全参数微调], [95.03%], [+5.29%], [86.03%（−6.17%）],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [三种 CNN 在自写验证集（391 字）上的迁移微调结果与源域遗忘对比],
) <tab:finetune-results>

由 @tab:finetune-results 可以得到以下分析结论：首先，仅微调分类头能够在几乎不损失源域性能的前提下温和提升目标书写者准确率（CASIA-10k 下降均不超过 1.13 个百分点），其中 SmallResNet 仅下降 0.20 个百分点，但目标域增益有限（+0.33% \~ +2.65%），说明跨域偏差主要源于卷积层对个人笔画粗细与连笔风格的底层响应差异。其次，全参数微调带来了大幅度的目标域性能跃升：三种模型的自写测试集 Top-1 分别提升至 96.69%（BasicCNN）、97.68%（SmallResNet）和 95.03%（DS-CNN），其中 SmallResNet 取得全场最高准确率且源域遗忘最小（仅下降 2.19 个百分点，仍维持在 92.32%）。相比之下，参数最紧凑的 DS-CNN 在全参数微调后源域下降最明显（−6.17%），说明轻量模型在仅 391 个单书写者样本上进行全量参数更新时更容易向目标风格偏移。因此，在需要兼顾个人识别与通用泛化的实际场景中，SmallResNet 配合小学习率全参数微调是最优选择；若以低参数量快速部署为主，则宜采用 DS-CNN 配合冻结主干微调策略。

== BatchNorm 与 LayerNorm 批大小敏感性消融实验

为检验归一化方法对批大小（Batch Size）的敏感性，本节在原定 20 类 CASIA-HWDB1.1 正式划分（训练集 4,076、验证集 717、测试集 1,193，输入 64 × 64）上固定 BasicCNN 主干，仅替换归一化层为标准 `nn.BatchNorm2d` 与显式 NCHW `LayerNorm2d`（在单样本 `(C, H, W)` 维度计算均值与方差，配合逐通道可学习仿射参数，不使用 `GroupNorm` 替代）。两模型参数量完全相同（均为 289,460），同一随机种子下共享相同初始卷积与全连接权重，在 `Batch Size ∈ {8, 16, 32, 64}` 与 3 个随机种子（42、43、44）下共完成 24 组 50 轮训练（AdamW，学习率 1e-3，权重衰减 1e-4，余弦退火至 1e-5）。汇总结果如 @tab:norm-ablation 所示，批大小敏感性曲线与综合性能对比见 @fig:norm-sensitivity 和 @fig:norm-summary。

#figure(
  {
    set text(size: 8.8pt)
    table(
      columns: (0.55fr, 0.5fr, 0.55fr, 1.05fr, 1.05fr, 0.7fr, 0.75fr, 0.8fr, 0.75fr),
      align: center + horizon,
      stroke: none,
      inset: (x: 1.8pt, y: 3.5pt),
      table.hline(stroke: 0.8pt),
      table.header([实验], [方法], [BS], [验证准确率（%）], [测试准确率（%）], [最佳轮次], [耗时/轮(s)], [峰值显存(MB)], [BS=1(ms)]),
      table.hline(stroke: 0.5pt),
      [A1], [BN], [8], [97.81 ± 0.21], [96.54 ± 0.34], [46.0], [4.948], [69.61], [0.7458],
      [A2], [BN], [16], [97.49 ± 0.28], [95.78 ± 0.21], [29.7], [2.663], [81.15], [0.7458],
      [A3], [BN], [32], [97.58 ± 0.21], [95.56 ± 0.55], [31.0], [1.886], [146.91], [0.7458],
      [A4], [BN], [64], [97.58 ± 0.21], [95.78 ± 0.51], [38.0], [1.811], [288.23], [0.7458],
      table.hline(stroke: 0.5pt),
      [B1], [LN], [8], [96.75 ± 0.29], [95.05 ± 0.15], [44.0], [4.412], [133.50], [1.3673],
      [B2], [LN], [16], [94.75 ± 0.45], [92.74 ± 0.73], [45.0], [3.336], [133.73], [1.3673],
      [B3], [LN], [32], [94.05 ± 0.89], [92.76 ± 0.27], [46.7], [2.572], [257.84], [1.3673],
      [B4], [LN], [64], [91.82 ± 1.62], [91.51 ± 0.86], [47.7], [2.795], [512.34], [1.3673],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [20 类 BasicCNN 上 BatchNorm2d 与 LayerNorm2d 消融实验结果（3 随机种子均值 ± 标准差）],
) <tab:norm-ablation>

#figure(
  image("figures/norm_bs_vs_acc.png", width: 82%),
  caption: [BatchNorm2d 与 LayerNorm2d 在不同批大小下的最佳验证准确率变化（Mean ± Std）],
) <fig:norm-sensitivity>

#figure(
  image("figures/norm_summary.png", width: 100%),
  caption: [BN 与 LN 的测试准确率、最佳轮次与单图推理耗时（BS=1）汇总对比],
) <fig:norm-summary>

实测结果显示，BatchNorm2d 在全部四种批大小下的准确率、收敛速度、显存占用和推理延迟上均全面优于显式 LayerNorm2d（测试集领先 1.49 \~ 4.27 个百分点，BS=1 推理耗时 0.7458 ms vs 1.3673 ms，快约 1.83 倍）。在批大小敏感性方面，BN 在 `BS = 8 ~ 64` 范围内的验证准确率极差仅为 0.32 个百分点（97.49% \~ 97.81%，标准差不超过 0.28%），表现出极强的稳定性，这是因为 64 × 64 图像经卷积后的二维特征图本身包含大量空间像素，即使 `BS=8` 也能提供充足的通道统计样本。相反，LN 在固定 50 轮预算下随 Batch Size 增大由 96.75% 明显下降至 91.82%（极差 4.93 个百分点，标准差由 0.29% 放大至 1.62%），最佳轮次后移至 44.0 \~ 47.7 轮，主要原因在于大批量降低了每轮参数更新次数，而缺乏 BN 通道尺度稳定化作用的 LN 收敛相对偏慢。

= 手写文章识别与交互展示

== 整行文字切分与单字识别流程

基于第 3 章的综合性能对比，选取 3,926 类识别能力最强、全参数微调后泛化最优的 SmallResNet 作为核心单字识别器，结合 OpenCV 构建端到端手写文章识别流程：首先对原图进行灰度化、3 × 3 高斯滤波与自适应高斯二值化（`blockSize=31, C=15`），通过连通域面积阈值（小于 18 像素）滤除纸面孤立噪点；随后裁除左右 2% 扫描边缘并计算水平墨量投影以切分文本行，对因笔画接近而合并的超高行在最小墨量水平谷底处执行二次分裂；在每行内部计算垂直墨量投影，先合并间距较小且总宽合理的左右偏旁碎片，再对过宽的粘连字符在垂直墨量谷底处分裂，最后收缩至紧致字符边界框；最终将全部裁剪字图统一缩放填充为 1 × 64 × 64 灰度张量，批量送入 SmallResNet 完成整页逐字识别，并将识别框与汉字直接叠加绘制回原图。

== 识别结果展示与分析

在自写验证页（391 字）与独立测试页（303 字）上的检测指标（IoU ≥ 0.5）与端到端识别结果如 @tab:article-ocr 所示。初版检测因水平投影阈值偏低将测试页中三组相邻行合并，导致检测 F1 仅为 55.51%；引入边缘裁除、自适应行阈值与超高行水平谷底分裂后，验证页检测 F1 提升至 97.13%（精确率 94.88%、召回率 99.49%），测试页检测精确率、召回率与 F1 均达到 97.69%（296/303）。在单字识别阶段，采用仅基于自写验证集微调 15 轮（`lr=1e-4`）的 SmallResNet 权重，测试页匹配框 Top-1 准确率由 Zero-shot 的 87.16%（258/296）跃升至 94.93%（281/296），整页字符错误率（CER）由 12.87% 骤降至 5.61%。

#figure(
  {
    set text(size: 9.2pt)
    table(
      columns: (1.05fr, 0.85fr, 0.85fr, 0.75fr, 1.15fr, 0.95fr, 0.75fr, 0.75fr),
      align: center + horizon,
      stroke: none,
      inset: (x: 2pt, y: 4pt),
      table.hline(stroke: 0.8pt),
      table.header([页面], [检测 P], [检测 R], [检测 F1], [识别器], [匹配框 Top-1], [CER], [耗时(s)]),
      table.hline(stroke: 0.5pt),
      [验证页(391)], [94.88%], [99.49%], [97.13%], [SmallResNet（ZS）], [84.58%], [20.46%], [3.08],
      [测试页(303)], [97.69%], [97.69%], [97.69%], [SmallResNet（ZS）], [87.16%], [12.87%], [11.73],
      [测试页(303)], [97.69%], [97.69%], [97.69%], [SmallResNet（FT）], [94.93%], [5.61%], [11.59],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [OpenCV + SmallResNet 手写文章端到端检测与识别评估结果],
) <tab:article-ocr>

测试页端到端识别可视化效果如 @fig:test-ocr 所示（绿框表示检测且识别正确，红框表示检测正确但识别错误，蓝框表示检测边界偏差）。整页 12 行文本中，“物流动规律统筹运用新增线路车站装备等运输资源对全”“便民友好的现代化铁路运输产品体系更好地服务经济社会”“途出行需求科学制定列车运行径路停站方案和到发时刻在出”“行需求旺盛的区间扩充运能增加中间站停站提升干线高铁”“辐射效应促进人员跨区域流动京沪高铁列车将全部采用复”等多行实现全字正确识别。少数错误主要集中在形近字与轻微切分偏差上（如“据 → 掘”“车 → 卒”“复 → 哭”），后续结合中文语言模型重排序有望进一步降低 CER。

#figure(
  image("figures/test_annotated_ocr.png", width: 88%),
  caption: [自写测试页 OpenCV + 微调 SmallResNet 端到端识别标注结果],
) <fig:test-ocr>

= 实验结论

本实验围绕手写汉字单字识别与整页文章端到端识别完成了系统性的模型设计、消融分析与工程实现，主要结论如下：

（1）端到端卷积神经网络全面优于传统手工特征方案。在相同的 3,926 类划分下，BasicCNN、SmallResNet 与 DS-CNN 的公开/自写测试准确率均显著高于 HOG-MLP（73.95% / 48.68%），且三种 CNN 的单字推理速度也明显优于包含特征提取开销的 HOG-MLP（1.160 ms）。同时，纯 NumPy 手写卷积与池化前反向算子经双精度与数值梯度核验，误差均在 10⁻⁹ 量级以内，验证了底层实现的正确性。

（2）三种 CNN 各具精度与效率优势。SmallResNet（1.20M 参数）在公开测试集上取得最高 Top-1 准确率（94.62%）和 Top-5 准确率（99.16%）；DS-CNN（0.62M 参数）以最少参数量在 Zero-shot 自写测试集上取得最高 Top-1（89.74%），且跨书写者过拟合最轻，推理速度约为 SmallResNet 的 2.05 倍（0.878 ms vs 1.799 ms）；BasicCNN（0.79M 参数）推理最快（0.719 ms）。

（3）小样本全参数微调显著缓解跨书写者域偏移。仅利用自写验证集（391 字）进行全参数微调后，SmallResNet 在独立自写测试集上的准确率提升至 97.68%，且源域 CASIA-10k 仅下降 2.19 个百分点，表现出最优的域适应与抗遗忘平衡。

（4）20 类 BN/LN 消融实验表明，在 64 × 64 图像卷积网络中 BatchNorm2d 在准确率、收敛速度、推理延迟与显存占用上均全面优于显式 LayerNorm2d，且在 `BS = 8 ~ 64` 范围内极差仅为 0.32 个百分点，稳定性远高于固定 50 轮预算下的 LayerNorm2d（极差 4.93 个百分点）。

（5）OpenCV 切分与微调 SmallResNet 协同实现了高精度整页手写文章识别。通过自适应二值化、偏旁合并与水平/垂直谷底分裂，测试页检测精确率、召回率与 F1 均达 97.69%，整页识别 CER 降至 5.61%。后续工作可进一步引入基于候选 Top-K 的语言模型重排序以及轻量级目标检测网络，以进一步提升复杂版面与连笔字迹的识别鲁棒性。
= 附录 A　实验复现流程

== A.1 环境依赖配置

使用 Conda 创建 Python 3.11 环境，在 `code` 目录执行以下命令安装依赖：

```bash
conda create -n ex01 python=3.11 pip -y
conda activate ex01
python -m pip install -r requirements.txt
```

== A.2 数据准备

将官方 CASIA-HWDB1.1 数据按 `dataset/CASIA-HWDB1.1/train` 与 `dataset/CASIA-HWDB1.1/test` 放置，每个目录包含官方 `.gnt` 文件。公开训练集按书写者留出验证集。自写数据按 `dataset/handwritten/validation/characters` 和 `dataset/handwritten/test/characters` 分类放置，类别目录名使用汉字。数据目录也可通过 `basic_cnn.py`、`resnet.py` 或 `dscnn.py` 的 `--data` 与 `--handwritten` 指定。

== A.3 CNN 模型训练

以下训练入口调用同一pipeline，并分别选择 BasicCNN、SmallResNet 或 DS-CNN。首次完整训练建议先运行 smoke 检查数据及模型接口，再运行正式训练：

```bash
python basic_cnn.py --smoke --epochs 1 --models basic
python basic_cnn.py --models basic --epochs 50
python resnet.py --models resnet --epochs 50
python dscnn.py --models dscnn --epochs 50
```

训练结果默认写入 `result/full_casia`，其中保存划分、配置、最佳权重、训练记录和评估结果。恢复训练时将 `--resume` 指向原运行目录，并保留该目录配置。

== A.4 HOG-MLP 对照

先以训练 CNN 时生成的 `data_split.json` 固定书写者划分。`hog_features.py` 从 GNT 文件提取 HOG 特征并缓存，随后运行 MLP：

```bash
python hog_features.py
python hog_mlp.py
```

缓存写入 `dataset/hog_cache`，权重与评估写入 `result/hog_mlp`。公开测试集只用于最终评估。

== A.5 迁移诊断

迁移诊断使用已训练的 BasicCNN、SmallResNet、DS-CNN 权重。本报告对应的脚本使用自写验证集微调，并使用自写测试集及 CASIA 测试子集评估。根据基准权重位置检查并配置 `transfer_diagnose.py` 顶部 `MODELS` 路径，然后运行：

```bash
python transfer_diagnose.py
```

该实验比较 Zero-shot、分类头微调和全参数微调，并在自写测试集与 CASIA 子集上报告目标域收益和源域遗忘。

== A.6 BatchNorm 与 LayerNorm 消融

`bn_ln.py` 使用原始 20 类实验脚本，其中 LN 使用 GroupNorm(1, C) 实现，且单次运行使用一个随机种子。该实现与正文表格所述显式 LayerNorm2d、三个随机种子的实验不一致，无法直接复现表格数值。将对应的 ImageFolder 数据划分放在 `result/dataset`，可运行该版本进行对照：

```bash
python bn_ln.py --batch-sizes 8 16 32 64 --norms bn ln --epochs 50
```

结果默认保存到 `result/NORM_ABLATION`，包含逐轮记录、汇总表和曲线。



