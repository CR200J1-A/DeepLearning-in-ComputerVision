// 在本目录运行：typst compile 课程实验报告.typ
// 在 info 中填写封面信息，然后替换正文中的填写提示。
#let info = (
  title: "作业1：手写汉字识别",
  english-title: "Handwritten Chinese Character Recognition ",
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

［说明本实验的研究背景、20 类手写汉字识别任务、多模型对比目标以及手写句/整行文字切分与识别任务。］

== 实验流程

［在此处插入实验流程图。］

= 实验数据与可视化

== 公开数据集介绍与可视化

［说明公开数据集来源、类别设置、训练/验证/测试划分方式及样本可视化。］

== 自写验证集与测试集

［说明自写手写字及自写短句/文章的采集、预处理与划分方式，并展示代表性样本。］

= 实验模型设计与模型性能分析

== 实验参数设置

［统一说明输入尺寸、优化器、学习率、训练轮数、损失函数及软硬件环境表。］

== 基础卷积神经网络（BasicCNN）

=== 模型设计

［绘制/说明 BasicCNN 网络结构。］

=== 实验结果与性能分析

［展示训练/验证曲线、测试集混淆矩阵、特征图可视化与错误案例分析。］

=== 手写卷积验证与 HOG 特征对照

［可在此处放置纯 NumPy 手写算子梯度核对与 HOG + MLP 对照实验。］

== 残差网络（ResNet）

=== 模型设计

［绘制/说明 ResNet 网络结构与残差跳跃连接。］

=== 实验结果与性能分析

［展示训练/验证曲线、测试结果与消融/改进对比。］

== 深度可分离卷积神经网络（DS-CNN）

=== 模型设计

［绘制/说明深度可分离卷积结构与参数压缩原理。］

=== 实验结果与性能分析

［展示训练/验证曲线、参数量与推理速度对比。］

== 三种模型性能对比分析

［放一张汇总三线表对比三种模型的参数量、最佳轮次、训练耗时、单字推理耗时及各测试集准确率。］

== 模型迁移与微调分析

［说明自写验证集上的迁移/微调实验与效果对比。］

= 手写文章识别与交互展示

== 整行文字切分与单字识别流程

［说明投影切行、切字、粘连谷底分裂及逐字推理流程。］

== 识别结果展示与分析

［展示自写文章/句子的原图、切分框图与整行识别结果、字符准确率及典型错例分析。］

= 实验中遇到的问题与解决过程

［记录实验过程中遇到的异常现象、排查思路、解决办法及改动前后指标对比。］

= 实验结论

［结合实测结果总结各模型表现、适用场景与后续改进方向。］

= 附录：复现材料与代码说明

== 提交目录与代码文件结构

［列出源码、数据集、模型权重、结果目录及报告文件结构。］

== 环境依赖与代码复现说明

［列出环境依赖与训练、评估、推理复现命令。］
