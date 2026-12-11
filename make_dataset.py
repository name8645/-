"""
生成一个简洁的图像分割数据集（前景/背景二分类）。

数据形式与真实分割数据集保持一致：
    data/images/train/*.png   原始图像 (RGB, 128x128)
    data/masks/train/*.png    分割标签 (灰度, 0=背景, 255=目标)

运行一次即可生成全部数据，之后 train.py 直接读取，无需重复生成。
"""

import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

IMG_SIZE = 128
TRAIN_NUM = 400
VAL_NUM = 80
SEED = 2024


def make_background(size, rng, np_rng=None):
    """生成带渐变 + 噪声 + 模糊的纹理背景，避免网络只学到单一底色。

    np_rng 省略时沿用原行为的全局 numpy 随机状态，保持旧调用方式可用。
    """
    if np_rng is None:
        np_rng = np.random
    base = np.array([rng.randint(60, 190) for _ in range(3)], dtype=np.float32)
    # 垂直方向渐变
    grad = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(1.0, 1.3), size, dtype=np.float32)
    bg = base[None, None, :] * grad[:, None, None]
    # 高斯噪声
    noise = np_rng.normal(0, rng.uniform(4, 14), (size, size, 3)).astype(np.float32)
    bg = np.clip(bg + noise, 0, 255).astype(np.uint8)

    img = Image.fromarray(bg).filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.5)))
    return img


def draw_shape(draw_img, draw_mask, size, rng):
    """随机画一个几何形状：同时写到图像和掩码上。"""
    kind = rng.choice(["ellipse", "rect", "triangle"])

    w = rng.randint(26, 62)
    h = rng.randint(26, 62)
    cx = rng.randint(w // 2 + 4, size - w // 2 - 4)
    cy = rng.randint(h // 2 + 4, size - h // 2 - 4)
    box = [cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2]

    color = tuple(int(rng.randint(150, 255)) for _ in range(3))

    if kind == "ellipse":
        draw_img.ellipse(box, fill=color)
        draw_mask.ellipse(box, fill=255)
    elif kind == "rect":
        draw_img.rectangle(box, fill=color)
        draw_mask.rectangle(box, fill=255)
    else:
        # 正/倒三角
        if rng.random() < 0.5:
            pts = [(cx, cy - h // 2), (cx - w // 2, cy + h // 2), (cx + w // 2, cy + h // 2)]
        else:
            pts = [(cx, cy + h // 2), (cx - w // 2, cy - h // 2), (cx + w // 2, cy - h // 2)]
        draw_img.polygon(pts, fill=color)
        draw_mask.polygon(pts, fill=255)


def make_sample(seed):
    rng = random.Random(seed)
    # 局部 RandomState 与原全局 np.random.seed 产生完全相同的数值，但不污染全局随机状态
    np_rng = np.random.RandomState(seed % (2 ** 31))

    img = make_background(IMG_SIZE, rng, np_rng)
    mask = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)

    draw_img = ImageDraw.Draw(img)
    draw_mask = ImageDraw.Draw(mask)

    # 每张图 1~3 个目标
    for _ in range(rng.randint(1, 3)):
        draw_shape(draw_img, draw_mask, IMG_SIZE, rng)

    return img, mask


def build(split, num, root):
    img_dir = os.path.join(root, "images", split)
    mask_dir = os.path.join(root, "masks", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    base_seed = SEED if split == "train" else SEED + 100000
    for i in range(num):
        img, mask = make_sample(base_seed + i)
        name = f"{i:05d}.png"
        img.save(os.path.join(img_dir, name))
        mask.save(os.path.join(mask_dir, name))

    print(f"[{split}] 生成 {num} 张图像与掩码 -> {img_dir}")


if __name__ == "__main__":
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    build("train", TRAIN_NUM, root)
    build("val", VAL_NUM, root)
    print("数据集生成完毕：", root)
