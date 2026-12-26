环境复现说明

本包在 Python3.10、PyTorch2.1.0+cu121、torchvision0.16.0+cu121、MMCV2.1.0、MMEngine0.10.7、MMDetection3.3.0 下训练与验证。精确包版本见 versions.json；完整原环境记录见 pip_freeze.txt。后者用于溯源，不建议将所有无关包都安装。

已有原seq环境时直接激活使用，无需改驱动、重装环境或联网下载。其他机器请新建独立环境，分阶段安装，避免覆盖系统配置：

```bash
conda create -n rgbd_submission python=3.10 -y
conda activate rgbd_submission
python -m pip install setuptools==69.5.1 numpy==1.26.4
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
python -m pip install mmengine==0.10.7 mmdet==3.3.0 opencv-python==4.9.0.80 pycocotools==2.0.11 matplotlib==3.8.4 scipy Pillow
```

随后安装其余精确版本（尤其scipy和Pillow）：

```bash
python -m pip install -r requirements.txt
```

前两步已安装匹配的PyTorch和MMCV，pip应保留已满足的版本。实际torch运行时版本为2.1.0+cu121、torchvision为0.16.0+cu121（包元数据版本可能不带CUDA后缀），详见versions.json。上述安装命令仅为文档，提交包不会自动安装软件、下载模型或修改驱动。MMCV必须含编译CUDA算子，不能用mmcv-lite替代；若目标平台没有对应wheel，需要根据官方适配说明在独立环境解决。requirements.txt 固定基础包版本，CUDA wheel 由上述专用索引选择，不能只依靠默认PyPI安装来保证CUDA与MMCV算子匹配。

命令默认物理GPU0，可用 `--gpu` 明确选择其他GPU，不会自动占用其他卡。CPU可用于配置、文件与数据验证；模型推理和训练建议使用单卡24GB。`scripts/train_nohup.py` 在启动前检查所选卡至少有20000MiB空闲显存；不会停止或更改已有GPU进程。

使用兼容GPU需要目标机器已经具备适用的NVIDIA驱动。项目对旧PyTorch的libcuda.so查找兼容仅创建包内别名并在子进程启动前配置环境，不更改系统驱动或全局库路径。

```bash
python tools/verify_package.py --check-configs
```
