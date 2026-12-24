# CVDL2026 Interactive Neural Network Lab

参考 [LeNet-5 Visual Guide](https://sbondaryev.dev/articles/lenet) 设计的**真实 PyTorch Forward Hooks 交互式神经网络可视化平台**，同时覆盖实验一（手写汉字 CNN）与实验二（Image Captioning RNN / LSTM）。

## 启动方式

```powershell
& "C:\Users\Jyi-Lenovo\miniconda3\envs\pytorch_learning\python.exe" interactive_lab\app.py
```

浏览器打开：
- 首页：`http://127.0.0.1:8000/`
- 实验一（Handwritten Character Recognition Lab）：`http://127.0.0.1:8000/exp1.html`
- 实验二（Image Captioning Visual Guide）：`http://127.0.0.1:8000/exp2.html`

## 核心特性（零伪造数据）

- **实验一（真实 3,926 类 / 1×64×64 Option-A 权重）**：
  - `Basic CNN` / `SmallResNet` / `DS-CNN` 逐层真实 Feature Map（按需请求单层，后端缓存会话）
  - Raw / Activated 切换、Channel 选择、Min/Max/Mean/Std 统计与 Math 公式展开
  - `SmallResNet` 真实残差分支拆解（Main / `AvgPool+1×1 Conv+BN` Shortcut / Sum / ReLU）
  - `DS-CNN` 真实 Standard / Depthwise / Pointwise 分支与参数量公式对比
  - 读取 `experiment1/result/MANUAL_CNN/grad_check.json` 展示真实 NumPy 梯度核验误差
- **实验二（冻结 ResNet50 + Vanilla RNN / LSTM 真实权重）**：
  - ResNet50 逐层真实特征图（Conv1 Raw/Activated、MaxPool、Layer1–4）
  - 2048 维全局图像特征向量分页与点击查看任意维度数值
  - 手写展开真实 `LSTM` 门控计算（`f_t / i_t / g_t / o_t / c_t / h_t` 热力图与统计量）
  - Vanilla RNN vs LSTM 同步时间步播放与 Top-5 / Top-10 Softmax 概率分布
  - 展示真实 BLEU-1~4 评估指标（未计算的 METEOR/CIDEr/SPICE 明确标记为 N/A）
