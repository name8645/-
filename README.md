# 图像分割实验项目

一个可直接运行的 PyTorch 二分类语义分割实验：用程序合成的几何形状数据集训练简化 U-Net，把图像中的每个像素判为「背景」或「目标」。数据集无需下载，训练约 1 分钟出结果。

---

## 一、实际运行截图

以下三张图全部由本项目实际运行生成，保存在 `outputs/`，不是示意图。

### 1. 训练日志控制台

![训练日志控制台截图](outputs/train_console.png)

`make_shot.py` 把 `outputs/train_log.txt` 渲染成 PyCharm 控制台风格。图中能直接读到三段信息：

- 运行配置：cuda、训练集 400、验证集 80、15 epoch、batch 16、lr 1e-3、输入 3×128×128、参数量 0.48 M。
- 逐轮指标：每 epoch 同时打印 train 与 val 的 loss / acc / iou / dice，右侧是耗时。
- `*best` 标记：只在验证 IoU 刷新时保存权重。最后一次刷新出现在第 15 轮，最终 val IoU **0.9586**、acc **0.9928**、Dice **0.9788**。

### 2. 训练曲线

![训练曲线](outputs/loss_curve.png)

`train.py` 的 `plot_curves()` 从 `history.json` 读取记录并绘图，黑白灰配色，可直接用于报告。

- 左图：Train Loss 从 0.495 单调降到 0.044；Val Loss 从 0.541 降到 0.049，中间第 10 轮有一次明显反弹（0.132）。
- 右图：Val Pixel Acc 从 0.865 升至 0.993；Val IoU 从 0.224 升至 0.959。IoU 起步远低于 acc，说明初期模型几乎没分割出目标，靠背景像素把准确率撑起来了——这正是分割任务不能只看准确率的原因。

曲线整体分三段：第 1–2 轮快速学会「有目标」，第 3–9 轮轮廓逐步收紧，第 10–15 轮在 0.94–0.96 区间震荡收敛。

### 3. 分割结果对比

![分割结果对比](outputs/seg_result.png)

`predict.py` 加载最优权重，在验证集上均匀抽取 4 个样本（编号 0 / 26 / 52 / 79）。四列依次是原图、真实标签、预测结果、红色半透明叠加，左侧标注 IoU。

四个样本的 IoU 分别为 **1.000 / 0.998 / 0.998 / 0.999**。叠加图显示预测区域与真值轮廓基本重合，连三角形尖角都能保留；这类细节来自跳跃连接，仅靠深层语义特征通常会被池化抹掉。

---

## 二、这个问题在做什么

语义分割是「像素级分类」：输入一张 128×128×3 的图，输出同样大小的单通道图，每个位置给出该像素属于前景的概率。与整图分类相比，它要求模型同时理解「是什么」和「在哪里」。

本项目把它简化为二分类：背景 = 0，目标 = 255。网络最后一层用 1×1 卷积输出 logits，配合 `BCEWithLogitsLoss` 直接计算损失，不做手动 sigmoid，数值更稳定。

## 三、数据怎么来的

`make_dataset.py` 一次生成 400 张训练图 + 80 张验证图，固定种子 2024，结果可完全复现：

- 背景：随机基色叠加垂直渐变、高斯噪声和高斯模糊，避免模型只记住单一底色。
- 目标：每张图随机画 1–3 个椭圆 / 矩形 / 三角形，颜色取高亮区间，同时把同一形状画到掩码上。
- 掩码：灰度 PNG，只有 0 和 255 两个值；读取时归一化到 [0,1] 并按 >0.5 二值化。
- 增强：训练时随机水平 / 垂直翻转；验证集不做增强，保证指标可比。

合成数据的好处是标签绝对准确、边界清晰、无标注噪声，适合把精力集中在网络结构和训练流程本身。

## 四、模型结构

简化 U-Net，base=16，共 0.48 M 参数：

| 部分 | 结构 | 作用 |
|---|---|---|
| 编码器 | 4 级，`16→32→64→128` | 每级两次 3×3 卷积 + BN + ReLU，再用 MaxPool 下采样，逐级提取语义 |
| 解码器 | 3 次 ConvTranspose2d 上采样 | 把特征图从 16×16 恢复到 128×128 |
| 跳跃连接 | 同层编码特征与解码特征通道拼接 | 补回池化丢掉的位置和边缘信息，是小目标轮廓清晰的关键 |
| 输出层 | 1×1 卷积 → 1 通道 logits | 逐像素二分类 |

设计上的两个要点：BN 放在卷积和 ReLU 之间稳定训练；拼接而非相加保留全部通道信息。代码里加了中心裁剪，输入边长不是 8 的倍数时也不会因尺寸不匹配崩溃。

## 五、训练配置与指标

| 项目 | 配置 |
|---|---|
| 输入 | 3×128×128，归一化到 [0,1] |
| 损失 | BCEWithLogitsLoss |
| 优化器 | Adam，lr=1e-3 |
| 训练 | 15 epoch，batch size 16，seed 42 |
| 数据划分 | train 400 / val 80，文件名一一对应 |
| 保存策略 | 按验证 IoU 最优保存 `best_unet.pth` |

指标怎么读：

- **Pixel Acc**：全部像素中分类正确的比例。背景占比高时天然虚高，第 1 轮就有 0.865，但那时 IoU 只有 0.224。
- **IoU**：预测区域与真实区域的交集除以并集，直接衡量目标重合度，对边界误差敏感。本项目用它选最优模型。
- **Dice**：`2×交集 / (预测面积 + 真实面积)`，与 IoU 高度相关，数值通常更高。

三者的关系可以从截图看出来：acc 最先冲高，IoU 和 Dice 慢慢跟上；最终 acc 收敛在 0.993，IoU 在 0.96 附近，说明剩下的误差几乎都在目标边界上。

## 六、结果解读

| 来源 | Pixel Acc | IoU | Dice |
|---|---|---|---|
| 控制台截图（`train_log.txt`，第 15 轮） | 0.9928 | 0.9586 | 0.9788 |
| 曲线图（`history.json`，第 15 轮） | 0.9929 | 0.9594 | 0.9793 |

两组数字来自两次独立运行，差异在千分位量级，结论一致。展示时以控制台截图为准，曲线图用于说明趋势。

第 10 轮验证指标有一次集体回落（val loss 0.132、IoU 0.840），随后恢复。这是小数据集 + 随机增强下的正常抖动，不是发散；后续轮次没有再出现，最终指标仍在刷新。

## 七、目录结构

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

## 八、环境依赖与运行

实测环境：Python 3.14.6、torch 2.11.0+cu128、numpy 2.4.6、matplotlib 3.11.2、Pillow 11.3.0，CUDA 可用。

```bash
pip install -r requirements.txt
```

在项目根目录执行：

```bash
cd /d/DeepLearningCode/目标分割
D:/Anaconda3/python.exe train.py        # 训练；数据缺失时自动生成
D:/Anaconda3/python.exe predict.py      # 重新生成 outputs/seg_result.png
D:/Anaconda3/python.exe make_shot.py    # 重新生成 outputs/train_console.png
D:/Anaconda3/python.exe model.py        # 模型自检：输出尺寸与参数量
```

重新生成数据（结果与现有数据逐字节一致）：

```bash
D:/Anaconda3/python.exe make_dataset.py
```

`train.py` 不会自动写 `train_log.txt`。用最新日志刷新控制台截图，在 Git Bash 中：

```bash
D:/Anaconda3/python.exe train.py 2>&1 | tee outputs/train_log.txt
D:/Anaconda3/python.exe make_shot.py
```

## 九、注意事项

- 输入边长最好是 8 的倍数。非 8 倍数不会报错，但输出会下采样到 8 的倍数（127×125 → 120×120）；标准 128×128 不受影响。
- `predict.py` 使用 `weights_only=True` 加载权重，需 torch >= 1.13。
- `make_shot.py` 在 Windows 上用 Consolas + 微软雅黑；字体缺失时回退到 Pillow 默认字体，中文显示效果会下降。
- 完整备份：`D:/DeepLearningCode/目标分割_backup_20261211_160253`，含原始文件、隐藏目录和全部产物；校验清单 `D:/DeepLearningCode/backup_manifest_目标分割_backup_20261211_160253.sha256`。
