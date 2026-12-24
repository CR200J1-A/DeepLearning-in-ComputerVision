# Self-Captured Dataset Statistics

统计来源：`experiment2/dataset/own/captions.json`（version `1.3`，已审查规范化，共 `1.jpg`–`31.jpg`）。

## 1. 数据集总体概览

| 指标 | 数值 |
| :--- | :---: |
| 图片总数 | 31 |
| Caption 总数 | 155（每张 5 条） |
| 缺失图片数 | 0 |
| Caption 最短词数 | 13 |
| Caption 最长词数 | 23 |
| Caption 平均词数 | 16.72 |

---

## 2. 场景类别分布（`category`）

| 场景类别 (`category`) | 图片数量 | 占比 | 对应图片 |
| :--- | :---: | :---: | :--- |
| `traffic_transport` | 10 | 32.3% | `2.jpg`, `3.jpg`, `4.jpg`, `14.jpg`, `15.jpg`, `18.jpg`, `19.jpg`, `20.jpg`, `27.jpg`, `31.jpg` |
| `animal_pet` | 4 | 12.9% | `6.jpg`, `23.jpg`, `25.jpg`, `26.jpg` |
| `outdoor_street` | 4 | 12.9% | `5.jpg`, `11.jpg`, `16.jpg`, `21.jpg` |
| `indoor_workspace` | 3 | 9.7% | `10.jpg`, `12.jpg`, `29.jpg` |
| `indoor_portrait` | 2 | 6.5% | `9.jpg`, `30.jpg` |
| `indoor_object` | 2 | 6.5% | `8.jpg`, `17.jpg` |
| `indoor_scene` | 2 | 6.5% | `1.jpg`, `13.jpg` |
| `indoor_event` | 2 | 6.5% | `7.jpg`, `24.jpg` |
| `outdoor_nature` | 1 | 3.2% | `28.jpg` |
| `outdoor_landscape` | 1 | 3.2% | `22.jpg` |
| **合计** | **31** | **100.0%** | — |

---

## 3. 难度等级分布（`difficulty`）

| 难度等级 | 图片数量 | 占比 | 对应图片 |
| :--- | :---: | :---: | :--- |
| `easy` | 9 | 29.0% | `6.jpg`, `7.jpg`, `9.jpg`, `17.jpg`, `22.jpg`, `23.jpg`, `26.jpg`, `29.jpg`, `30.jpg` |
| `medium` | 14 | 45.2% | `1.jpg`, `5.jpg`, `8.jpg`, `10.jpg`, `11.jpg`, `13.jpg`, `14.jpg`, `15.jpg`, `18.jpg`, `21.jpg`, `24.jpg`, `25.jpg`, `27.jpg`, `28.jpg` |
| `hard` | 8 | 25.8% | `2.jpg`, `3.jpg`, `4.jpg`, `12.jpg`, `16.jpg`, `19.jpg`, `20.jpg`, `31.jpg` |
| **合计** | **31** | **100.0%** | — |

---

## 4. 光照条件分布（`lighting`）

| 光照条件 (`lighting`) | 图片数量 | 占比 | 对应图片 |
| :--- | :---: | :---: | :--- |
| `bright_indoor` | 12 | 38.7% | `1.jpg`, `6.jpg`, `8.jpg`, `9.jpg`, `10.jpg`, `12.jpg`, `13.jpg`, `14.jpg`, `17.jpg`, `23.jpg`, `29.jpg`, `30.jpg` |
| `overcast_daylight` | 5 | 16.1% | `5.jpg`, `16.jpg`, `19.jpg`, `25.jpg`, `28.jpg` |
| `sunny_daylight` | 5 | 16.1% | `11.jpg`, `21.jpg`, `22.jpg`, `27.jpg`, `31.jpg` |
| `stage_indoor` | 2 | 6.5% | `7.jpg`, `24.jpg` |
| `night_low_light` | 2 | 6.5% | `2.jpg`, `26.jpg` |
| `night_artificial` | 2 | 6.5% | `3.jpg`, `15.jpg` |
| `daylight_covered` | 2 | 6.5% | `4.jpg`, `20.jpg` |
| `daylight_hazy` | 1 | 3.2% | `18.jpg` |
| **合计** | **31** | **100.0%** | — |

---

## 5. 最新追加图片元数据（`27.jpg`–`31.jpg`）

| `image_id` | `file_name` | 分辨率 (W×H) | `category` | `subcategory` | `difficulty` | `lighting` |
| :---: | :--- | :---: | :--- | :--- | :---: | :--- |
| 27 | `27.jpg` | 4096×3072 | `traffic_transport` | `city_bus_stop` | `medium` | `sunny_daylight` |
| 28 | `28.jpg` | 4608×3456 | `outdoor_nature` | `grape_vines` | `medium` | `overcast_daylight` |
| 29 | `29.jpg` | 4096×3072 | `indoor_workspace` | `laptop_desk` | `easy` | `bright_indoor` |
| 30 | `30.jpg` | 869×698 | `indoor_portrait` | `two_men_suits` | `easy` | `bright_indoor` |
| 31 | `31.jpg` | 2800×2100 | `traffic_transport` | `coach_bus_group` | `hard` | `sunny_daylight` |
