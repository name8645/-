"""
分割结果可视化：加载训练好的模型，在验证集上出分割效果对比图。

输出：
    outputs/seg_result.png   原图 | 真实标签 | 预测结果 | 叠加显示
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import SegDataset
from model import UNet

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
CKPT_PATH = os.path.join(OUT_DIR, "best_unet.pth")

NUM_SHOW = 4


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(CKPT_PATH):
        raise FileNotFoundError(f"未找到模型权重: {CKPT_PATH}，请先运行 train.py")

    model = UNet(in_ch=3, num_classes=1, base=16).to(device)
    # weights_only 避免加载权重时执行任意 pickle 代码
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device, weights_only=True))
    model.eval()

    val_set = SegDataset(DATA_DIR, "val", augment=False)
    if len(val_set) == 0:
        raise RuntimeError("验证集为空，无法生成结果图")

    # 均匀抽样几张，保证样本多样；样本不足时自动缩减
    num_show = min(NUM_SHOW, len(val_set))
    idxs = np.linspace(0, len(val_set) - 1, num_show).astype(int)

    fig, axes = plt.subplots(num_show, 4, squeeze=False,
                             figsize=(11, 2.7 * num_show), dpi=150)
    titles = ["Image", "Ground Truth", "Prediction", "Overlay"]

    for r, idx in enumerate(idxs):
        img, mask = val_set[idx]
        with torch.no_grad():
            logit = model(img[None].to(device))
            prob = torch.sigmoid(logit)[0, 0].cpu().numpy()
        pred = (prob > 0.5).astype(np.float32)
        gt = mask[0].numpy()
        img_np = img.permute(1, 2, 0).numpy()

        union = ((pred + gt) > 0).sum()
        iou = (pred * gt).sum() / union if union else 0.0

        # 预测区域用红色半透明覆盖到原图上
        overlay = img_np.copy()
        overlay[..., 0] = np.where(pred > 0.5, 1.0, overlay[..., 0])
        overlay[..., 1] = np.where(pred > 0.5, overlay[..., 1] * 0.45, overlay[..., 1])
        overlay[..., 2] = np.where(pred > 0.5, overlay[..., 2] * 0.45, overlay[..., 2])

        panels = [img_np, gt, pred, overlay]
        for c in range(4):
            ax = axes[r, c]
            ax.imshow(panels[c], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=11)
        axes[r, 0].set_ylabel(f"sample {idx}\nIoU={iou:.3f}", fontsize=9)

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    save_path = os.path.join(OUT_DIR, "seg_result.png")
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"分割结果图已保存: {save_path}")


if __name__ == "__main__":
    main()
