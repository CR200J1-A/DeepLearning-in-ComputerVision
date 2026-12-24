# Self-Captured Dataset Caption Review & Normalization Report

## 1. 审查范围与规范

本次审查覆盖 `experiment2/dataset/own/` 下全部 **12 张自摄图像**及其对应的 **60 条英文 Caption**（每张 5 条，保留原有 MS COCO JSON 结构及 `file_name`/`image_id` 不变），重点对照视觉内容执行以下规范：

- 自然、简洁的英文句子，统一采用一般现在时或现在进行时；
- 每条描述控制在 8～25 个英文单词（修订后实测：最短 14 词，最长 23 词，平均 17.88 词）；
- 优先描述主体、动作、关键物体和场景，不堆砌无关背景；
- 严格剔除无法从图像直接确认的推测（如 `sleeping`、`napping`、`asleep`、`tired`、`wet`、`student`、`coworker`、`waiting`、`hot meal`、`to board`、`to take a picture` 等）；
- 准确区分单复数与易混淆名词（如 `harness` 与 `leash`、多个红色购物袋、`bicycle` 与 `electric scooter`）。

> [!NOTE]
> 以下对比表重点列出每张图片的**首要参考描述（`caption_1`）**修订前后差异；各图片其余辅助描述（`caption_2`–`caption_5`）也已同步按上述规范完成审查与修订，并写入 `captions.json` 与 `captions.csv`。

---

## 2. 逐图审查与修订明细

| 图片 | 原始首要描述（`caption_1`） | 修订后首要描述（`caption_1`） | 主要修改理由 |
| :--- | :--- | :--- | :--- |
| **1.jpg** | A young man wearing glasses and a denim shirt sits in a cafeteria holding a cell phone. | A young man wearing glasses and a denim shirt sits at a cafeteria table holding a cell phone. | 明确空间关系为 `at a cafeteria table`；同步在辅助描述中移除无法直接确认的 `student` 与 `hot meal`。 |
| **2.jpg** ⭐ | A view from inside a car driving down a highway at night with brake lights ahead. | Two cars drive ahead along a dark highway at night with illuminated taillights and a green exit sign. | **重点优化**：明确车辆数量（`Two cars`）、夜间高速场景（`dark highway at night`）与右侧绿色出口标识；将主观推测 `brake lights` 改为客观的 `illuminated taillights`；同步移除辅助描述中无法由反光/模糊确认的 `wet`。 |
| **3.jpg** | A group of passengers walks across an airport tarmac at night toward a parked airplane. | A group of people walks across an airport tarmac at night toward a parked white airplane. | 使用更客观的主体类别 `people` 替代 `passengers`，补充飞机颜色特征；同步移除辅助描述中推断意图的 `to board`。 |
| **4.jpg** | A crowd of people walks down stairs onto a busy train station platform between two trains. | A crowd of people walks down stairs toward a train station platform between two parked trains. | 将 `onto` 调整为更符合空间位置的 `toward`，并明确列车处于停靠状态 `parked trains`；移除辅助描述中的身份推断 `commuters`。 |
| **5.jpg** ⭐ | People ride a bicycle and a scooter down a road lined with tall green trees. | Two people ride a bicycle and an electric scooter down a road lined with green trees. | **重点优化**：明确骑行人数为 `Two people`，并将座式电动车准确表述为 `electric scooter`；同步修正辅助描述中的复数误用（`riding bikes` → `riding a bicycle and an electric scooter`）。 |
| **6.jpg** ⭐ | A small brown rabbit wearing a harness leash stands on its hind legs inside a green plastic tub. | A small brown rabbit wearing a harness attached to a leash stands upright inside a green plastic tub. | **重点优化**：清晰区分穿在身上的胸背带（`harness`）与连接其上的牵引绳（`leash`），改为 `wearing a harness attached to a leash`，避免物品名称混淆。 |
| **7.jpg** | A young man wearing glasses and a dark jacket speaks into a microphone while holding a sheet of paper. | A young man wearing glasses and a dark jacket holds a microphone and a sheet of paper in front of a dark backdrop. | 静态照片中仅能确认为手持麦克风和纸张，难以百分之百确认正在发声讲话，改为客观动作 `holds a microphone and a sheet of paper`；同步移除辅助描述中的 `student` 与 `reads from`。 |
| **8.jpg** ⭐ | An open red plastic shopping bag on a white tiled floor is filled with snacks and bottled drinks. | Two red plastic shopping bags sit on a tiled floor, with the open bag filled with snacks and drinks. | **重点优化**：原描述遗漏了画面左侧可见的第二个红色塑料购物袋，修订后明确复数数量 `Two red plastic shopping bags`，并准确区分敞口装满物品的袋子。 |
| **9.jpg** ⭐ | A young man wearing glasses and a white shirt sleeps leaning against a beige wall. | A young man wearing glasses and a white shirt sits leaning against a beige wall with his eyes closed. | **重点优化**：将无法仅凭单帧确认的 `sleeps` 修改为客观姿态描述 `sits leaning against a beige wall with his eyes closed`；同步移除辅助描述中的 `napping`、`tired`、`sleeping`。 |
| **10.jpg** | A young man in a black hoodie sits in an office chair holding a cell phone up in front of his face. | A young man in a black hoodie sits in an office chair holding a phone in front of his face. | 精简冗余介词 `up` 使表达更贴近 MS COCO 风格；同步移除辅助描述中的身份/意图/状态推测（`student`、`relaxes`、`to take a picture`）。 |
| **11.jpg** ⭐ | A person wearing a black hoodie and tan pants stands on a sidewalk holding a white tote bag. | A person in a black hoodie and tan pants stands on a sidewalk carrying a white tote bag. | **重点核验**：经高清原图复核，人物双脚位于路缘石旁且姿态相对静止，未呈现明显迈步动态，因此保留 **`stands`** 而非 `walking`；同步移除辅助描述中推断意图的 `waits`。 |
| **12.jpg** ⭐ | A young man wearing a black hoodie leans back in an office chair asleep while another man works behind him. | A young man in a black hoodie leans back in a chair with eyes closed while another man uses a phone. | **重点优化**：将无法直接确认的 `asleep` 替换为客观状态 `with eyes closed`；经高清原图复核，后方男子低头双手持手机操作，故将宽泛的 `works` 修正为 `uses a phone`；同步移除辅助描述中的 `naps`、`sleeping`、`coworker`。 |

---

## 3. 核验结论

- **JSON 合法性**：已通过 PowerShell `ConvertFrom-Json` 校验，格式合法。
- **文件完整性**：`captions.json` 中全部 12 条 `file_name` 均在 `experiment2/dataset/own/` 下真实存在，缺失数为 **0**。
- **词数合规性**：60 条 Caption 词数范围 **14～23 词**（平均 **17.88 词**），全部符合 8～25 词规范。
- **工程隔离**：未修改任何 ResNet50 特征缓存文件，未重新提取特征，未修改 RNN/LSTM 模型及训练代码。
