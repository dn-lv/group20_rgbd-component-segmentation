# 复现说明

本包默认用于复核既有成果。全部命令在包根目录执行；运行检查、Demo、评估或预测均不会自动训练。

## 1. 复现范围与文件

| 范围 | 需要的材料 | 可以复核的内容 |
|---|---|---|
| 配对 Demo | 随包样例与最佳权重 | 输入读取、真实推理、GT 和前后预测 |
| 完整验证与预测 | 外部完整 `data-seq/` 与最佳权重 | 2,584 张 val 指标、2,112 张 test CSV |
| 阶段训练 | 完整数据与对应初始化权重 | 重做六轮阶段，并选模、验证、导出 |

| 权重 | 作用 |
|---|---|
| `weights/baseline_rgbd.pth` | 原四通道 RGB-D 基线最佳第 6 轮；直接评估、预测 |
| `weights/baseline_init.pth` | 基线六轮阶段初始化，来自 RGB，深度通道初始为零 |
| `weights/improved_rgbd.pth` | 最终改进版；最后六轮微调阶段的最佳第 1 轮 |
| `weights/improved_init.pth` | 最后六轮微调阶段初始化，即前序几何门控 RGB-D 最佳第 6 轮 |

阶段路径为：基线从已有 RGB checkpoint 进入四通道 RGB-D 六轮；最终改进从前序几何门控 RGB-D checkpoint 进入小目标局部监督六轮。后者的初始化已经包含前序增强 RGB 和几何门控训练成果。本包提供当前阶段所需文件，不要求先重训这些历史阶段，也不声称从 COCO 开始重现全部历史。

## 2. 环境与设备

已验证环境：Python 3.10、PyTorch 2.1.0+cu121、torchvision 0.16.0+cu121、MMCV 2.1.0、MMEngine 0.10.7、MMDetection 3.3.0、NumPy 1.26.4。完整安装步骤及版本清单见 `environment/INSTALL.md` 和 `environment/versions.json`。MMCV 必须包含编译算子，`mmcv-lite` 不能替代。

已有可用 `seq` 环境可直接使用，无需重新安装或修改系统驱动。原实验采用 RTX 4090、FP32；训练 batch=1、梯度累积=2，未设置 6GB 显存比例上限。

```bash
conda activate seq
python -c "import torch,torchvision,mmcv,mmengine,mmdet,numpy; from mmcv.ops import MultiScaleDeformableAttention; print(torch.__version__,torchvision.__version__,mmcv.__version__,mmengine.__version__,mmdet.__version__,numpy.__version__)"
python tools/run.py --help
python scripts/train_nohup.py --help
python tools/verify_package.py --check-configs
```

下述 `--gpu 0` 显式选择物理 GPU 0，可按实际授权改成其他编号。入口在导入 PyTorch 前设置可见设备，程序内部 `cuda:0` 对应选择的物理卡。不要再设置冲突的 `CUDA_VISIBLE_DEVICES`。若需要本机 CUDA 库发现兼容处理，由运行入口在本包运行目录内处理，不修改系统驱动。

## 3. 数据与配置路由

完整数据目录需要 `annotations/train.json`、`annotations/val.json`、`test_images.json`，以及各 JSON 引用的 RGB 和原始深度文件。数据字段、统计与输出协议见 `data_contract.md`。随包 `examples/` 只有 12 张 val 和 2 张 test，用于演示；不能用于全量指标复核或训练。

若原始数据只有 `annotations/train/*.json.gz`、`annotations/val/*.json.gz` 逐场景标注，先在完整数据根合并一次。已存在上述合并文件时直接使用；随包工具会在指定数据目录写入合并标注，不修改原始分片：

```bash
python tools/prepare_data.py --data-root /path/to/data-seq
```

合并时检查重复 ID、图像/深度路径、类别与 train/val 图像 ID 不重叠。完整元数据的参考哈希见 `results/data_versions.json`。

固定深度统计位于 `assets/depth_stats.json`，只来源于 128 张 train 图。评估、预测和阶段训练都沿用该统计，不能用 val/test 或 Demo 样本重新估计。

| 入口 | 配置 |
|---|---|
| baseline 训练、评估、预测 | `configs/baseline_rgbd.py` |
| improved 训练与训练内验证 | `configs/improved_train.py` |
| improved 最终评估、预测、Demo | `configs/improved_rgbd.py` |

`tools/run.py` 按动作自动路由，训练和评估入口使用对应固定配置。训练内验证用于选 checkpoint，完整评估与预测加载选出的权重。复现时直接使用表中的对应入口。

先检查路径与模型配置，`--dry-run` 不推理、不训练：

```bash
python tools/run.py evaluate --model baseline --data-root examples --device cpu --dry-run
python tools/run.py evaluate --model improved --data-root examples --device cpu --dry-run
python tools/run.py train --model improved --data-root /path/to/data-seq --device cpu --dry-run
```

## 4. Demo

```bash
python demo/run_demo.py --data-root examples --gpu 0
```

浏览器打开 `reports/visualizations/index.html`。两模型顺序加载，图集包含 RGB、深度显示、GT、两模型预测与 GT 检出变化。缓存会检查输入、源码、配置和权重；强制重新推理加 `--refresh`，仅离线重绘加 `--render-only`。

展示固定 score≥0.5、mask IoU≥0.5、一对一匹配。TP/FP、召回、gained/lost 是示例统计，不是 COCO AP。深度灰度图仅为显示，模型读取原始深度和逐图尺度。自定义输入需按 `python demo/run_demo.py --help` 提供真实 RGB/深度配对、深度尺度、无效编码与可选 GT；无 GT 不能计算真实匹配统计。

## 5. 完整 val 复核

```bash
python tools/run.py evaluate --model baseline --data-root /path/to/data-seq --gpu 0 --work-dir outputs/baseline_val
python tools/run.py evaluate --model improved --data-root /path/to/data-seq --gpu 0 --work-dir outputs/improved_val
```

默认读取两套随包最佳权重，在 `annotations/val.json` 全量评估，不更新参数。每次工作目录保留解析配置、日志与结果。需改用同模型的其他 checkpoint 时加 `--checkpoint /path/to/model.pth`。

| 模型 | APₛ | Mask AP | AP50 | AP75 | APm | APl |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.324 | 0.643 | 0.866 | 0.698 | 0.698 | 0.701 |
| improved | 0.594 | 0.823 | 0.934 | 0.863 | 0.845 | 0.925 |

以上为完整 val 历史结果，来源见 `results/` 指标与证据。直接加载同权重应能在报告精度下复核；重训可能受随机性影响。若复核明显不符，优先核查数据版本、匹配配置、深度尺度和统计、输入通道顺序、类别映射及输出掩码。

这组比较报告经过多阶段训练的完整方案结果，尚未完成系统的单模块消融。val 参与选模，复核不构成独立 test 评分。

## 6. 导出与校验 test

```bash
python tools/run.py predict --model baseline --data-root /path/to/data-seq --metadata /path/to/data-seq/test_images.json --gpu 0 --output outputs/baseline_test.csv
python tools/run.py predict --model improved --data-root /path/to/data-seq --metadata /path/to/data-seq/test_images.json --gpu 0 --output outputs/improved_test.csv
python tools/validate_submission.py outputs/baseline_test.csv --metadata /path/to/data-seq/test_images.json
python tools/validate_submission.py outputs/improved_test.csv --metadata /path/to/data-seq/test_images.json
```

默认导出 score 阈值为 0.05，每图最多 100 个实例。不要将 Demo 的 0.5 阈值误当作正式导出阈值。`--limit` 仅适合局部预测调试或测速；由其产生的部分 CSV 不能作为完整提交。

现有完整 CSV 无需重新推理即可校验：

```bash
python tools/validate_submission.py predictions/baseline_rgbd.csv --metadata assets/full_test_images.json
python tools/validate_submission.py predictions/submission.csv --metadata assets/full_test_images.json
```

分别为 2,112 图/90,979 实例与 2,112 图/95,387 实例。实例数量不是准确率。test 无真值，校验仅证明 ID 覆盖、类别/分数合法、实例上限与全部 RLE 可解码，不产生 test AP。

## 7. 测速

```bash
python tools/run.py benchmark --model baseline --data-root /path/to/data-seq --gpu 0 --limit 20 --warmup 5 --repeats 3 --work-dir outputs/benchmark_baseline
python tools/run.py benchmark --model improved --data-root /path/to/data-seq --gpu 0 --limit 20 --warmup 5 --repeats 3 --work-dir outputs/benchmark_improved
```

比较时固定设备、输入列表、精度、预热与重复次数，分别保存 JSON。最终改进版历史全 test 均值约 0.3018 秒/图，计时含读取、预处理、FP32 模型与后处理，不含 RLE/CSV，排除前 5 张预热；它是最终组合方案的实测，不是某模块独立成本。CPU 运行需可用的对应算子，计时不能和 GPU 结果混比。

## 8. nohup 重做六轮阶段

仅在确实需要重训时执行以下命令。两个任务在同一卡上依次运行，初始化权重与原最佳权重保留不覆盖。

```bash
python scripts/train_nohup.py --model baseline --data-root /path/to/data-seq --gpu 0

# 前一个任务完成后，再运行改进版。
python scripts/train_nohup.py --model improved --data-root /path/to/data-seq --gpu 0
```

启动器使用 nohup 与独立进程会话，输出工作目录和日志位置。阶段训练后自动重新加载该次最佳权重完整 val 复核；有 test 元数据时继续预测与 CSV 校验。训练日志、命令与结果保存在独立 `outputs/<model>/<时间戳>/`；`outputs/latest_progress.txt` 定期刷新。以启动器实际输出为准，不将原项目历史进度文件当作新任务状态。

基线配置六轮，在第 2、4、6 轮验证；最终改进训练配置六轮，每轮验证。两者均以 APₛ 保存最佳 checkpoint。历史选择分别为基线第 6 轮、改进最后阶段第 1 轮；第 1 轮最好不意味着只执行过一轮。最后阶段取消骨干冻结，使用较小学习率、全图样本、轻度 RGB 颜色扰动和同步翻转。

前台调试方式：

```bash
python tools/run.py train --model improved --data-root /path/to/data-seq --gpu 0 --work-dir outputs/improved_retrain
```

`--resume` 用于继续同一训练工作目录的中断状态，恢复优化器和进度，不能与新阶段初始化混用。使用前先查 `python tools/run.py train --help`，确认 checkpoint 与配置属于同一阶段。

## 9. 记录与结论边界

保留命令、数据划分、GPU、依赖版本、随机种子、解析配置、初始化和最佳 checkpoint、完整日志及指标。新训练的成绩写入新工作目录，不替换历史证据。这里只支持重做已提供初始化的训练阶段；没有多随机种子显著性或真实场景泛化结论，也不能把完整组合增益归因于单个模块。

需要核查固定统计时，可运行 `python tools/compute_depth_stats.py --help` 并输出到新文件；该脚本仅从 train 固定采样，不应使用 val/test。评估与重训不要求重新计算统计。
