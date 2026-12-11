"""
简化版 U-Net 分割网络。

结构（对应课本 9.4 节 FCN / U-Net 思路）：
    编码器 4 级下采样，逐级提特征；
    解码器逐级上采样，并把同级编码特征通过跳跃连接拼回来，恢复空间细节；
    最后一层 1x1 卷积输出单通道 logits（背景/前景二分类）。
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Conv3x3 -> BN -> ReLU 串联两次。"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    """最大池化下采样 + 卷积。"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.net(x)


def _crop_to_match(skip, target):
    """中心裁剪 skip 到 target 的空间尺寸，兼容边长非 8 倍数的输入。"""
    _, _, h, w = target.shape
    sh, sw = skip.shape[2:]
    if (sh, sw) == (h, w):
        return skip
    if sh < h or sw < w:
        raise ValueError(f"跳跃连接尺寸 {sh}x{sw} 小于上采样结果 {h}x{w}，无法对齐")
    y, x = (sh - h) // 2, (sw - w) // 2
    return skip[:, :, y:y + h, x:x + w]


class Up(nn.Module):
    """上采样 + 与编码器特征在通道维拼接 + 卷积。"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([_crop_to_match(skip, x), x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_ch=3, num_classes=1, base=16):
        super().__init__()
        self.inc = DoubleConv(in_ch, base)               # 128 -> 128
        self.down1 = Down(base, base * 2)                # 128 -> 64
        self.down2 = Down(base * 2, base * 4)            # 64  -> 32
        self.down3 = Down(base * 4, base * 8)            # 32  -> 16
        self.up1 = Up(base * 8, base * 4)                # 16  -> 32
        self.up2 = Up(base * 4, base * 2)                # 32  -> 64
        self.up3 = Up(base * 2, base)                    # 64  -> 128
        self.outc = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        return self.outc(x)


if __name__ == "__main__":
    net = UNet()
    y = net(torch.randn(2, 3, 128, 128))
    print("输出尺寸:", tuple(y.shape))
    print("参数量: %.2f M" % (sum(p.numel() for p in net.parameters()) / 1e6))
