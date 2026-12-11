# 图像分割实验项目

基于 PyTorch 的简化 U-Net 二分类语义分割实验。数据集为程序合成的几何形状（背景 / 目标），无需下载；训练后输出权重、曲线、结果对比图和实验报告用截图。

## 实际运行截图

以下图片均由本项目实际运行生成，存放在 `outputs/`，不是示意图。

### 1. 训练日志控制台截图

由 `make_shot.py` 把 `outputs/train_log.txt` 渲染成控制台风格图片。显示 15 个 epoch 的完整训练过程、每轮 train/val 指标、耗时以及 `*best` 权重保存标记。

![训练日志控制台截图](outputs/train_console.png)

最终输出：最优验证 IoU = **0.9586**，val acc = **0.9928**，Dice = **0.9788**；模型保存至 `outputs/best_unet.pth`。

### 2. Loss 与验证指标曲线

由 `train.py` 调用 `plot_curves()` 生成，左右分别为训练/验证 Loss 曲线和验证 Pixel Acc / IoU 曲线。黑白灰配色，可直接放进实验报告。

![训练曲线](outputs/loss_curve.png)

### 3. 分割结果对比

由 `predict.py` 加载最优权重后，在验证集上均匀抽取 4 个样本生成。四列依次为：原图 Image、真实标签 Ground Truth、预测结果 Prediction、红色半透明叠加 Overlay；每张样本左侧标注编号与 IoU。

![分割结果对比](outputs/seg_result.png)

抽样样本 0 / 26 / 52 / 79 的 IoU 分别为 1.000 / 0.998 / 0.998 / 0.999，预测轮廓与真值基本重合。

## 目录结构

```
目标分割/
├── data/                       # 合成数据集（已生成，无需重新生成）
│   ├── images/{train,val}/     # RGB 原图，128x128，PNG
│   └── masks/{train,val}/      # 灰度掩码，0=背景，255=目标，PNG
├── outputs/                    # 实验产物与上面的运行截图
│   ├── best_unet.pth           # 最优验证 IoU 模型权重
│   ├── history.json            # 各 epoch 的 loss / 指标记录
│   ├── loss_curve.png          # Loss 与准确率/IoU 曲线
│   ├── seg_result.png          # 原图 | 真值 | 预测 | 叠加
│   ├── train_log.txt           # 训练日志（make_shot.py 的输入）
│   └── train_console.png       # 控制台风格截图
├── dataset.py                  # SegDataset：读取、归一化、随机翻转增强
├── make_dataset.py             # 生成合成数据集
├── make_shot.py                # 把训练日志渲染成控制台风格截图
├── model.py                    # UNet 定义
├── predict.py                  # 加载权重并输出分割对比图
├── train.py                    # 训练、验证、保存权重与曲线
├── requirements.txt            # 运行依赖声明
└── README.md                   # 本文档
```

## 环境依赖

实测环境：Python 3.14.6、torch 2.11.0+cu128、numpy 2.4.6、matplotlib 3.11.2、Pillow 11.3.0，CUDA 可用。

```bash
pip install -r requirements.txt
```

## 快速开始

在项目根目录执行（按实际解释器路径调整）：

```bash
cd /d/DeepLearningCode/目标分割
D:/Anaconda3/python.exe train.py        # 训练；数据缺失时自动生成
D:/Anaconda3/python.exe predict.py      # 重新生成 outputs/seg_result.png
D:/Anaconda3/python.exe make_shot.py    # 重新生成 outputs/train_console.png
D:/Anaconda3/python.exe model.py        # 模型自检：输出尺寸与参数量
```

如需重新生成数据（结果与现有数据逐字节一致）：

```bash
D:/Anaconda3/python.exe make_dataset.py
```

`train.py` 不会自动写 `train_log.txt`。若要用最新训练日志刷新控制台截图，在 Git Bash 中这样跑：

```bash
D:/Anaconda3/python.exe train.py 2>&1 | tee outputs/train_log.txt
D:/Anaconda3/python.exe make_shot.py
```

## 方法与配置

| 项目 | 配置 |
|---|---|
| 任务 | 前景/背景二分类分割 |
| 输入 | 3x128x128，归一化到 [0,1] |
| 网络 | 简化 U-Net，base=16，4 级下采样 + 3 次跳跃连接 |
| 参数量 | 0.48 M |
| 损失 | BCEWithLogitsLoss |
| 优化器 | Adam，lr=1e-3 |
| 训练 | 15 epoch，batch size 16，seed 42 |
| 增强 | 训练随机水平/垂直翻转 |
| 验证 | Pixel Acc、IoU、Dice，按最优 IoU 保存权重 |

数据划分：train 400 张，val 80 张；图像和掩码按文件名一一对应。

## 实验结果

验证集：Pixel Acc **0.9928**，IoU **0.9586**，Dice **0.9788**（15 epoch，CUDA，与上方截图一致）。

## 注意事项

- 模型要求输入边长最好为 8 的倍数。非 8 倍数输入不会报错，但输出会被下采样到 8 的倍数（如 127x125 → 120x120）；标准 128x128 不受影响。
- `predict.py` 使用 `weights_only=True` 加载权重，需 torch >= 1.13。
- `make_shot.py` 在 Windows 上使用 Consolas + 微软雅黑；字体缺失时会回退到 Pillow 默认字体，中文显示效果可能下降。
- 完整项目备份位于 `D:/DeepLearningCode/目标分割_backup_20261211_160253`，含原始文件、隐藏目录和全部产物；校验清单为 `D:/DeepLearningCode/backup_manifest_目标分割_backup_20261211_160253.sha256`。
