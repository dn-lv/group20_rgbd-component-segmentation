# RGB-D 改进前后对比 Demo

此 Demo 比较四通道 **Mask2Former RGB-D baseline** 与最终 **Mask2Former RGB-D improved**。两者都接收同一 RGB-D 输入，按相同阈值显示预测。默认使用打包的验证图、深度和真实实例掩码；无需联网，也无需重新训练。

在提交包根目录执行，使用已经安装项目依赖的 Python：

```bash
python demo/run_demo.py --gpu 0
```

默认物理 GPU 0，可通过 `--gpu` 明确指定其他卡；两个模型按顺序加载，前一个释放后再加载下一个。首次运行进行预测并保存缓存，之后输入、源码和权重校验一致时复用缓存。若服务器需要项目局部 CUDA 库别名，运行时工具会在导入 Torch 前自动重新启动进程，不修改系统驱动。

完成后用浏览器打开 `reports/visualizations/index.html`，下拉选择图片，展开错误与局部边界对比。HTML 和 PNG 可直接离线浏览；重新生成需要对应 Python 环境、模型权重和算子。

```bash
# 只运行一个打包样本，使用独立输出目录保留全部样本图集。
python demo/run_demo.py --sample-id 201961005 --gpu 0 --output reports/demo_one

# 仅重新绘制已有缓存，不初始化 GPU。
python demo/run_demo.py --render-only

# 强制重新计算预测。
python demo/run_demo.py --refresh --gpu 0
```

CPU 可用 `--device cpu`，但完整 Mask2Former 推理较慢，且要求安装的 MMCV/PyTorch 支持相应 CPU 算子。默认展示已有离线结果无需 CPU 或 GPU 推理。

## 自己的 RGB-D 图像

```bash
python demo/run_demo.py \
  --rgb /path/image.png --depth /path/depth.png \
  --depth-scale 0.0001 --invalid-code 0 \
  --gt /path/annotations.json --sample-id 123 \
  --output reports/custom_demo --gpu 0
```

深度为与 RGB 对齐、尺寸相同的 uint16 PNG，`depth_scale` 是该图每个编码值对应的米数，须使用实际元数据，不能为新图片直接套用样例数值。示例图片为 1024×1024；模型按配置处理输入并输出原图尺寸掩码。

`--gt` 可省略；没有 GT 时展示两模型和前景差异，不计算 TP/FP/FN、匹配或召回。需要展示真实标注时，GT JSON 支持以下格式：

- 标准 COCO 文件，包含 `images` 与 `annotations`；使用 `--sample-id` 选择对应 image ID，或按文件名匹配。
- 当前图片的 annotation 列表，每项含 `segmentation`；支持 COCO polygon、压缩或非压缩 RLE。
- 单个 `{size: [H,W], counts: ...}` RLE 对象，作为一个实例。

多实例应分别给出掩码；不可把整张语义前景掩码当作多个实例。GT 只用于展示和统计，不输入模型。无标注 test 图不能展示真实掩码，也没有 test 精度。

## 图集内容与统计口径

每图六个面板：原 RGB、仅用于显示的 p1/p99 灰度深度、GT、baseline、improved、GT 检出变化。预测掩码颜色按匹配 GT 对齐，紫红色表示未匹配预测；差异面板青色为新检出、红色为丢失、绿色为两者检出、灰色为两者漏检。

固定 `score ≥ 0.5`、`mask IoU ≥ 0.5`，预测按分数排序、贪心一对一匹配，每图最多 100 个预测。局部图包含找回或丢失的小目标、仍漏检的小目标、未匹配预测以及掩码重叠/边界对比。局部边界图绿色为 GT 轮廓、紫红为预测；IoU 不足可能同时来自位置、分裂和边界问题，不能自动断言都是边界误差。

`summary.json`、`paired_cases.csv` 与 `cases.json` 保存选例统计、匹配 IoU 和错误详情。**这些固定阈值统计不是 COCO AP**；样例含密集或小目标较多的图片，不代表完整验证集的无偏估计。完整验证指标与计时口径请看 `project_summary.md`。

缓存保存在输出目录的 `cache/`，记录输入图、深度、源码和权重的 SHA-256，用于防止误用旧模型预测。`run_manifest.json` 记录本次图集来源。
