"""
图像分割模型训练脚本（PyTorch）

在 PyCharm 中直接运行本文件即可：先自动检查数据集，没有就生成；
然后训练、验证、保存最优模型、输出 Loss / 准确率曲线。

关键超参数集中在下面的 Config 中，改这里即可。
"""

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SegDataset
from model import UNet

# ----------------------------- 配置 -----------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
CKPT_PATH = os.path.join(OUT_DIR, "best_unet.pth")

EPOCHS = 15
BATCH_SIZE = 16
LR = 1e-3
NUM_WORKERS = 0
SEED = 42


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """验证：返回 平均loss、像素准确率、IoU、Dice。"""
    model.eval()
    total_loss, inter, union, correct, total = 0.0, 0.0, 0.0, 0.0, 0.0

    for img, mask in loader:
        img, mask = img.to(device), mask.to(device)
        logit = model(img)
        loss = criterion(logit, mask)
        total_loss += loss.item() * img.size(0)

        pred = (torch.sigmoid(logit) > 0.5).float()
        inter += (pred * mask).sum().item()
        union += ((pred + mask) > 0).sum().item()
        correct += (pred == mask).sum().item()
        total += mask.numel()

    n = len(loader.dataset)
    iou = inter / (union + 1e-6)
    dice = 2 * inter / (union + inter + 1e-6)
    return total_loss / n, correct / total, iou, dice


def plot_curves(history, save_path):
    """Loss 变化 + 准确率/IoU 曲线（黑白灰配色，适合直接放进报告）。"""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)

    # (1) Loss
    axes[0].plot(epochs, history["train_loss"], color="black", linestyle="-", marker="o",
                 markersize=4, linewidth=1.6, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], color="dimgray", linestyle="--", marker="s",
                 markersize=4, linewidth=1.6, label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (BCE)")
    axes[0].set_title("Training / Validation Loss")
    axes[0].grid(alpha=0.3, linestyle=":")
    axes[0].legend(frameon=False)

    # (2) 指标
    axes[1].plot(epochs, history["val_acc"], color="black", linestyle="-", marker="o",
                 markersize=4, linewidth=1.6, label="Val Pixel Acc")
    axes[1].plot(epochs, history["val_iou"], color="dimgray", linestyle="--", marker="^",
                 markersize=4, linewidth=1.6, label="Val IoU")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Validation Accuracy / IoU")
    axes[1].grid(alpha=0.3, linestyle=":")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"曲线已保存: {save_path}")


def main():
    set_seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. 数据集准备
    if not all(os.path.isdir(os.path.join(DATA_DIR, "images", split))
               for split in ("train", "val")):
        print("未检测到完整数据集，正在生成 ...")
        import make_dataset
        make_dataset.build("train", make_dataset.TRAIN_NUM, DATA_DIR)
        make_dataset.build("val", make_dataset.VAL_NUM, DATA_DIR)

    train_set = SegDataset(DATA_DIR, "train", augment=True)
    val_set = SegDataset(DATA_DIR, "val", augment=False)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 78)
    print(f"设备: {device}  训练集: {len(train_set)}  验证集: {len(val_set)}")
    print(f"Epochs: {EPOCHS}  Batch: {BATCH_SIZE}  LR: {LR}  输入: 3x128x128")
    print("=" * 78)

    # 2. 模型 / 损失 / 优化器
    model = UNet(in_ch=3, num_classes=1, base=16).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    n_param = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"模型参数量: {n_param:.2f} M\n")

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "train_iou": [],
               "val_acc": [], "val_iou": [], "val_dice": []}
    best_iou = 0.0

    # 3. 训练循环
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        run_loss, correct, inter, union, total = 0.0, 0.0, 0.0, 0.0, 0.0

        for step, (img, mask) in enumerate(train_loader, 1):
            img, mask = img.to(device), mask.to(device)

            logit = model(img)
            loss = criterion(logit, mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            run_loss += loss.item() * img.size(0)
            with torch.no_grad():
                pred = (torch.sigmoid(logit) > 0.5).float()
                correct += (pred == mask).sum().item()
                inter += (pred * mask).sum().item()
                union += ((pred + mask) > 0).sum().item()
                total += mask.numel()

        train_loss = run_loss / len(train_set)
        train_acc = correct / total
        train_iou = inter / (union + 1e-6)

        val_loss, val_acc, val_iou, val_dice = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_iou"].append(train_iou)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_iou"].append(val_iou)
        history["val_dice"].append(val_dice)

        flag = ""
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), CKPT_PATH)
            flag = "  *best"

        print(f"Epoch [{epoch:02d}/{EPOCHS}]  "
              f"train loss {train_loss:.4f}  acc {train_acc:.4f}  iou {train_iou:.4f}  |  "
              f"val loss {val_loss:.4f}  acc {val_acc:.4f}  iou {val_iou:.4f}  "
              f"dice {val_dice:.4f}  |  {time.time() - t0:.1f}s{flag}")

    # 4. 收尾
    print("=" * 78)
    print(f"训练完成，最优验证 IoU = {best_iou:.4f}，模型已保存至 {CKPT_PATH}")

    plot_curves(history, os.path.join(OUT_DIR, "loss_curve.png"))
    with open(os.path.join(OUT_DIR, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
