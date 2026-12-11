"""
把训练日志渲染成一张 PyCharm 控制台风格的截图，方便直接放进实验报告。

运行：python make_shot.py
输出：outputs/train_console.png
"""

import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(ROOT, "outputs", "train_log.txt")
OUT_PATH = os.path.join(ROOT, "outputs", "train_console.png")

FONT_PATH = "C:/Windows/Fonts/consola.ttf"   # Consolas（英文/数字）
CJK_FONT_PATH = "C:/Windows/Fonts/msyh.ttc"  # 微软雅黑（中文兜底）
FONT_SIZE = 15
LINE_GAP = 7

BG = (30, 31, 34)        # 控制台背景
TITLE_BG = (43, 45, 48)  # 顶部标签栏
FG = (169, 183, 198)     # 普通文本
BAR = (60, 63, 65)


def load_font(path, size):
    """字体缺失时退回 Pillow 默认字体，保证脚本在非 Windows 环境也能运行。"""
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default(size)


def is_cjk(ch):
    return ord(ch) > 127


def text_width(s, f, cf):
    return sum((cf if is_cjk(c) else f).getlength(c) for c in s)


def draw_text(draw, xy, s, f, cf, fill):
    """逐字符绘制，中文走中文字体，英文数字走等宽字体。"""
    x, y = xy
    for c in s:
        if is_cjk(c):
            draw.text((x, y), c, font=cf, fill=fill)
            x += cf.getlength(c)
        else:
            draw.text((x, y), c, font=f, fill=fill)
            x += f.getlength(c)


def main():
    if not os.path.isfile(LOG_PATH):
        raise FileNotFoundError(f"未找到训练日志: {LOG_PATH}")
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        lines = f.read().rstrip("\n").split("\n")
    if not lines:
        raise ValueError(f"训练日志为空: {LOG_PATH}")

    font = load_font(FONT_PATH, FONT_SIZE)
    cjk_font = load_font(CJK_FONT_PATH, FONT_SIZE)
    title_font = load_font(FONT_PATH, 13)
    title_cjk = load_font(CJK_FONT_PATH, 12)

    line_h = FONT_SIZE + LINE_GAP
    pad_x, pad_y = 22, 18
    title_h = 36

    max_w = max(text_width(s, font, cjk_font) for s in lines)
    width = int(max_w) + pad_x * 2
    height = title_h + pad_y * 2 + line_h * len(lines)

    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)

    # 顶部标签栏
    draw.rectangle([0, 0, width, title_h], fill=TITLE_BG)
    draw.line([0, title_h, width, title_h], fill=BAR, width=1)
    draw_text(draw, (pad_x, 11), "train.py", title_font, title_cjk, (220, 225, 230))
    draw.text((pad_x + 78, 11), "Run", font=title_font, fill=(120, 125, 130))

    # 正文
    y = title_h + pad_y
    for s in lines:
        color = FG
        if "Epoch" in s:
            color = (200, 214, 230)
        if "*best" in s:
            color = (126, 200, 120)
        if s.startswith("="):
            color = (110, 115, 120)
        draw_text(draw, (pad_x, y), s, font, cjk_font, color)
        y += line_h

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    img.save(OUT_PATH)
    print("控制台截图已保存:", OUT_PATH, img.size)


if __name__ == "__main__":
    main()
