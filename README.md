# 电子元器件 RGB-D 小目标实例分割

本文件夹整理了可独立使用的 **Mask2Former RGB-D 基线**与**最终改进版**，包含代码、固定配置、阶段初始化权重、最佳权重、完整 test CSV、验证证据和配对 Demo。默认使用已有成果；查看文档或运行检查不会启动训练。

## 结果

以下为全部 **2,584 张 val 图**上的 COCO 实例掩码指标，范围为 0–1。主指标为 Mask APₛ@[0.50:0.95]。

| 模型                   |       APₛ |   Mask AP |      AP50 |      AP75 |       APm |       APl |
| ---------------------- | --------: | --------: | --------: | --------: | --------: | --------: |
| Mask2Former RGB-D 基线 |     0.324 |     0.643 |     0.866 |     0.698 |     0.698 |     0.701 |
| 最终改进版             | **0.594** | **0.823** | **0.934** | **0.863** | **0.845** | **0.925** |
| 绝对差值               |    +0.270 |    +0.180 |    +0.068 |    +0.165 |    +0.147 |    +0.224 |

改进包含独立几何分支、有效性门控、多尺度残差融合、小目标局部与边界监督、候选质量排序。上表比较的是经过多阶段训练的完整方案结果；**尚未完成系统的单模块消融**，不能把全部提升归因于某个结构。训练只用 train，val 用于评估与选模；test 无标注，仅输出预测。

## 主要内容

```text
README.md                    使用入口与结果概览
project_summary.md           项目总结
configs/                     基线、改进训练及最终评估配置
rgbd/                        深度读取、预处理、几何编码与门控融合
small_target/                小目标增强、局部监督与辅助训练模块
tools/                       训练、评估、预测、测速、校验
scripts/                     nohup 训练与自动验证入口
predictions/                 基线与最终改进版的完整 test CSV
examples/                    12 张 val、2 张 test 的配对输入
demo/                        改进前后真实推理与可视化入口
reports/                     图集及配对案例
results/                     指标、来源记录与原始验证证据
assets/                      固定深度统计、test 元数据、任务要求
environment/                 环境安装与版本记录
docs/                        方法、数据、复现与要求映射说明
MANIFEST.json                文件哈希清单
```

完整数据集和 Conda 环境未复制到包内。全量评估或训练需要另行指定原始 `data-seq/`；随包样例用于演示，不能代替完整 val。

## 快速使用

在本文件夹根目录执行，先进入已安装项目依赖的 Python 环境，例如 `conda activate seq`。环境版本及安装步骤见 [environment/INSTALL.md](environment/INSTALL.md)。命令中的 `--gpu 0` 指物理 GPU 0，可按实际授权设备更改。

```bash
# 检查文件、权重和配置，不启动训练。
python tools/verify_package.py --check-configs

# 检查完整提交文件：位置参数是 CSV 路径。
python tools/validate_submission.py predictions/submission.csv --metadata assets/full_test_images.json

# 用随包 RGB-D 样例重新生成改进前后图集。
python demo/run_demo.py --data-root examples --gpu 0

# 完整 val 复核：将路径替换为真实完整数据目录。
python tools/run.py evaluate --model baseline --data-root /path/to/data-seq --gpu 0 --work-dir outputs/baseline_val
python tools/run.py evaluate --model improved --data-root /path/to/data-seq --gpu 0 --work-dir outputs/improved_val
```

Demo 入口为 [reports/visualizations/index.html](reports/visualizations/index.html)。展示采用 score≥0.5、mask IoU≥0.5 的一对一匹配；样例 TP/FP/召回不是 COCO AP。

## 提交与复现

- 最终改进版：[`predictions/submission.csv`](predictions/submission.csv)，2,112 张图、95,387 个预测实例。
- 原 RGB-D 基线：[`predictions/baseline_rgbd.csv`](predictions/baseline_rgbd.csv)，2,112 张图、90,979 个预测实例。
- 训练复现：[`docs/reproducibility.md`](docs/reproducibility.md)，包含 nohup、进度查看、完整评估和 test 导出命令。
- 方法与边界：[`docs/model_card.md`](docs/model_card.md)；数据与 CSV：[`docs/data_contract.md`](docs/data_contract.md)。

训练入口从对应 `*_init.pth` 开始重做六轮阶段，不自动重做前序训练。改进版每轮验证，选中的是该阶段第 1 轮；基线在第 2、4、6 轮验证，最佳为第 6 轮。原始日志与配置保留真实实验参数，新运行写入独立 `outputs/` 工作目录。
