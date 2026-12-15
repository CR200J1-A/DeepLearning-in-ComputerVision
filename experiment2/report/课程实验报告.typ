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
  image("figures/experiment2_pipeline.svg", width: 90%),
  caption: [图像描述生成与双解码器对比实验流程],
) <fig:experiment2-pipeline>

= 实验数据与可视化

== 公开训练数据

［说明公开数据集来源（如 Flickr8k / COCO Caption）、训练/验证/测试划分数量、词表构建规则（词频阈值、特殊标记 `<pad>`/`<bos>`/`<eos>`/`<unk>`）及最大序列长度。］

== 自摄验证集与测试集

［说明自摄日常照片总数（≥ 30 张）、按场景划分验证集（如 10 张）与测试集（如 20 张）的方式、每张照片 1\~2 句英文参考描述的编写规范，并展示代表性样本与参考句。］

= 实验模型设计与模型性能分析

== 图像编码器与公共实验设置

［说明冻结的预训练 CNN（如 ResNet / ConvNeXt 等）及图像特征缓存方式、如何将图像特征映射为解码器初始隐状态、词嵌入维度、隐藏层维度、Teacher Forcing 与填充位置损失屏蔽策略，以及统一超参数与软硬件环境表。］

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
