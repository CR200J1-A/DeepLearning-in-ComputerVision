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

= 实验方法与模型框架

== 字块检测与识别

［说明检测器与候选框生成方式，比较至少三种 CNN 识别器的结构，绘制从页面输入到识别结果的模型框架图。］

== 对照实验与评价指标

［说明各模型共用的候选框、输入尺寸和训练预算，给出验证集选择策略与评价指标。说明如何固定网络结构比较 BatchNorm 和 LayerNorm 对批大小的敏感性。］

= 实验结果与案例分析

== 检测和识别结果

［报告 IoU ≥ 0.5 时的检测精确率与召回率，以及三种识别器在人工裁剪测试字上的 Top-1 准确率。］

// 三线表与引用示例。
// #figure(
//   table(
//     columns: (1.5fr, 1fr, 1fr),
//     align: center,
//     stroke: none,
//     inset: (x: 4pt, y: 6pt),
//     table.hline(stroke: 0.8pt),
//     table.header([模型], [Top-1 准确率], [单字推理时间]),
//     table.hline(stroke: 0.5pt),
//     [［模型名称］], [［百分比］], [［时间及单位］],
//     table.hline(stroke: 0.8pt),
//   ),
//   caption: [识别结果对比],
// ) <tab:results>
// 在正文中用 @tab:results 引用该表。

== 训练过程与计算开销

［展示训练和验证分类错误率曲线，报告参数量、每轮训练时间、最佳验证轮次和同一设备上的单字推理时间。］

== 归一化对批大小的敏感性

［比较不同批大小下 BatchNorm 和 LayerNorm 的实验结果。］

== 成功与失败案例

［并列展示输入、人工标注和模型预测，说明成功依据，分析漏检、错检或形近字误判的原因。］

= 实验中遇到的问题与解决过程

［记录异常现象、排查过程及解决办法，用改动前后的日志、输出或指标说明效果。］

= 实验结论

［结合实测结果回答实验目的中的问题，说明适用条件和可改进之处。］

// 完成选做加分项时，取消以下两行的注释。
// = 选做加分项
// ［说明扩展方案、对照条件，以及它对准确率与计算开销的影响。］

= 复现材料与参考资料

== 数据与代码

［填写可供教师或助教下载的压缩包链接及提取码，列出标注、划分清单、环境依赖和运行命令。］

== 参考资料

［列出实际使用的数据集、论文、预训练模型和参考代码。］
