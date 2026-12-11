"""数据集读取与预处理。"""

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class SegDataset(Dataset):
    """读取 images/<split> 与 masks/<split> 中同名的图像/掩码对。"""

    def __init__(self, root, split="train", augment=False):
        self.img_dir = os.path.join(root, "images", split)
        self.mask_dir = os.path.join(root, "masks", split)
        if not os.path.isdir(self.img_dir):
            raise FileNotFoundError(f"图像目录不存在: {self.img_dir}")
        if not os.path.isdir(self.mask_dir):
            raise FileNotFoundError(f"掩码目录不存在: {self.mask_dir}")

        self.names = sorted(os.listdir(self.img_dir))
        missing = [n for n in self.names
                   if not os.path.isfile(os.path.join(self.mask_dir, n))]
        if missing:
            raise FileNotFoundError(
                f"{self.mask_dir} 中缺少 {len(missing)} 个掩码，例如: {missing[:3]}"
            )
        self.augment = augment

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        # 用 with 及时关闭文件句柄，避免长训练中句柄累积
        with Image.open(os.path.join(self.img_dir, name)) as img_file:
            img = np.asarray(img_file.convert("RGB"), dtype=np.float32) / 255.0
        with Image.open(os.path.join(self.mask_dir, name)) as mask_file:
            mask = np.asarray(mask_file.convert("L"), dtype=np.float32) / 255.0
        mask = (mask > 0.5).astype(np.float32)

        # 随机翻转增强（训练集）
        if self.augment:
            if np.random.rand() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if np.random.rand() < 0.5:
                img, mask = img[::-1, :], mask[::-1, :]

        # HWC -> CHW
        img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        mask = torch.from_numpy(np.ascontiguousarray(mask))[None]  # (1, H, W)
        return img, mask
