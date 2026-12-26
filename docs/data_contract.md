# 数据与输出约定

## 数据目录

完整数据集通过 `--data-root` 外部指定，本包未复制全部数据。保留元数据中的相对路径结构：

```text
data-seq/
├── annotations/
│   ├── train.json       # 14,432 张 train 图的 COCO 实例标注
│   └── val.json         # 2,584 张 val 图的 COCO 实例标注
├── test_images.json     # 2,112 张无标注 test 图的元数据
└── ...                  # 元数据引用的 RGB 与原始深度文件
```

RGB 与深度空间对齐，原图及最终导出的掩码均为 1024×1024。深度为 uint16 PNG；不能使用可视化灰度图替代原始深度。随包 `examples/` 采用相同字段约定，仅用于 Demo。

原数据若仅有逐场景 `annotations/{train,val}/*.json.gz`，可用 `python tools/prepare_data.py --data-root /path/to/data-seq` 生成上述合并文件；已有合并文件时无需重做。

## 元数据字段

train/val 使用 COCO 顶层 `images`、`annotations`、`categories`。每个图像记录包含：

| 字段 | 含义 |
|---|---|
| `id` | 唯一图像编号，匹配标注和输出 |
| `file_name` | 相对于数据根的 RGB 路径 |
| `height`, `width` | 原图高、宽，均为 1024 |
| `depth_file_name` | 相对于数据根的深度路径 |
| `depth_scale_m` | 原始深度值乘以该系数得到米 |
| `depth_invalid_code` | 本图无效原始深度编码 |

必须逐图读取实际 `depth_scale_m` 与无效编码，不能把示例参数套用于全部图像。test 元数据也使用 `images`，但没有用于精度计算的实例真值。

单类为 `category_id=1, name=component`；模型内部标签为 0，导出时映射回 1。实例标注使用 COCO 的 `id`、`image_id`、`category_id`、`segmentation`、`bbox`、`area`、`iscrowd`。掩码交给 pycocotools 解码，不能将 bbox AP 当作 Mask AP。

## 深度与同步处理

```text
valid = raw_depth != depth_invalid_code
depth_m = float(raw_depth) * depth_scale_m
D = (clip(depth_m, clip_low, clip_high) - mean_m) / std_m
D[~valid] = 0
```

固定统计为 `assets/depth_stats.json`，只由固定 128 张 train 图估计。评估、预测和阶段训练沿用该文件，不在 val/test 重新估计。精确参数与采样图像编号以 JSON 为准。

基线输入 `[R,G,B,D]`；改进输入 `[R,G,B,D,V]`，V 为有效性。RGB 均值 `[123.675,116.28,103.53]`、标准差 `[58.395,57.12,57.375]`。D 已先完成深度标准化，V 保持 0/1。加载器直接输出 RGB，不能使用会重新排列或丢弃深度的默认通道处理替换自定义预处理器。

几何变换必须同步作用于 RGB、深度、有效性与掩码。改进方案在几何处理后以 0.999 阈值重新二值化有效性，清零无效深度，再计算局部相对深度与梯度。训练与最终评估分别使用随包对应配置。

## 划分边界

- train 标注用于梯度更新；空标注过滤遵循实际配置。
- val 标注用于完整评估与选择最佳权重，不进行梯度更新。
- test 只有输入元数据，用于预测与格式校验，没有本地 test AP。
- COCO APₛ 使用 evaluator 的面积与 IoU 协议；辅助训练中的面积阈值和 Demo 展示阈值不能替代它。

## CSV 协议

文件恰好两列：`image_id,PredictionString`，每个 test ID 一行，无重复、无缺失、无额外 ID。`PredictionString` 为 JSON 列表，每项为：

```json
{
  "category_id": 1,
  "score": 0.9,
  "segmentation": {
    "size": [1024, 1024],
    "counts": "COCO compressed RLE string"
  }
}
```

每图最多 100 个实例，无预测填 `[]`。score 为 [0,1] 的有限数值，类别为 1，`counts` 为 COCO 压缩 RLE 字符串。RLE 解码后必须为非空的 1024×1024 掩码。使用 CSV 库处理 JSON 内的引号和逗号，不手工拼接整行。默认模型导出阈值为 0.05。

```bash
python tools/validate_submission.py predictions/submission.csv --metadata assets/full_test_images.json
```

校验检查全体 ID、字段、分数、实例上限以及逐个 RLE 解码。通过只说明提交结构合法，不说明预测精度。

## 配对展示约定

Demo 固定 score≥0.5、mask IoU≥0.5，按置信度排序进行一对一匹配。对同一真值显示两者共同检出、仅改进版检出、仅基线检出与两者共同漏检。颜色用于辅助区分实例，不能仅根据预测颜色推断跨模型身份。

展示 precision/recall、TP/FP 与 gained/lost 都不是 COCO AP。12 张 val 演示图不能用于估计完整 val 的无偏表现；2 张 test 演示图没有 GT。归一化深度图只是显示手段，不能进入模型取代原始深度。
