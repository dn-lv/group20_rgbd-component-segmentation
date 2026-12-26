# 指标与证据索引

`metrics_comparison.json` 是项目主结果：同一完整 val 划分的 2,584 张图，基线 APₛ=0.324，最终改进版 APₛ=0.594。主指标为 COCO Mask APₛ@[0.50:0.95]。

| 材料 | 含义 |
|---|---|
| `evidence/baseline/` | 基线原始训练、独立完整 val、test 导出、CSV 校验日志 |
| `evidence/improved/training.log` | 最后六轮微调与每轮选模记录，最佳为第 1 轮 |
| `evidence/improved/selection_validation.log` | 训练阶段设置下的选中权重复核 |
| `evidence/improved/full_validation.log` | 最终固定配置的完整 val 复核，对应主结果 0.594 |
| `evidence/improved/test_predictions.log` | 最终 2,112 张 test 预测与历史效率记录 |
| `evidence/improved/csv_validation.log` | 最终 CSV 全部压缩 RLE 的原始校验记录 |
| `evidence/improved/original_*_config.py` | 原实验解析配置的原样存档，仅作证据 |
| `training_curves.json` | 最后六轮的阶段选模曲线，不与最终主结果混用 |
| `benchmark.json` | 最终方案历史全 test 计时范围与设备信息 |
| `provenance.json` | 原始文件来源、原始副本哈希、权重角色及划分用途 |
| `data_versions.json` | 完整数据元数据的文件哈希与图像数量 |
| `verification/` | 本次整理时的检查命令、完整输出、状态和结果 |

选模过程由训练记录追溯，主结果以完整验证日志为准。原始证据保留历史路径；实际复现使用包内 `configs/` 和统一入口，通过 `--data-root` 指定外部数据，不依赖旧运行目录。

`reports/visualizations/summary.json` 属于 12 张 val 示例的固定阈值统计，不是这份完整 val COCO AP。迁移验证生成的两张 test 示例 CSV 仅用于逐实例一致性检查，不能拿来提交。可提交的完整文件位于 `predictions/`。

所有精度均为 val；test 无真值，仅用于生成预测与格式检查。完整方案经过多阶段训练，尚未完成系统的单模块消融，不能把全部差值归因于单一结构。文件完整性以包根目录 `MANIFEST.json` 为准。
