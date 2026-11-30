# -*- coding: utf-8 -*-
"""生成测试样本：AI 生成图 / 异源拼接 / 复制-移动克隆
所有篡改区域坐标都是已知的，用来验证检测工具能否定位。
"""
import os
from PIL import Image

import _bootstrap  # noqa: F401  把仓库根加入 sys.path
from aiforensic.config import SAMPLES

S = str(SAMPLES)


def clean_ai():
    """去掉右下角 pollinations 水印，模拟“下载后转存”的 AI 图"""
    im = Image.open(os.path.join(S, "ai_diffusion.jpg")).convert("RGB")
    im = im.crop((0, 0, im.width, im.height - 44))
    im.save(os.path.join(S, "ai_gen_1.jpg"), quality=96, subsampling=0)
    print("ai_gen_1.jpg", im.size, "ground truth = AI generated (diffusion)")


def splice():
    """把城市天际线贴到海岸图的天空里：异源拼接，GT 区域已知"""
    base = Image.open(os.path.join(S, "real_a1.jpg")).convert("RGB")
    src = Image.open(os.path.join(S, "real_b2.jpg")).convert("RGB")
    patch = src.crop((370, 240, 780, 450)).resize((410, 210), Image.LANCZOS)
    box = (395, 115, 395 + 410, 115 + 210)          # GT: x0,y0,x1,y1
    base.paste(patch, box[:2])
    base.save(os.path.join(S, "forged_splice.jpg"), quality=94, subsampling=0)
    print("forged_splice.jpg GT region =", box)


def clone():
    """把一朵云复制到另一处，并写入 Photoshop 软件标记：克隆 + 元数据痕迹"""
    im = Image.open(os.path.join(S, "real_a1.jpg")).convert("RGB")
    patch = im.crop((690, 130, 900, 260))            # 源：一朵云
    box = (250, 55, 250 + 210, 55 + 130)             # 目标位置
    im.paste(patch, box[:2])
    exif = Image.Exif()
    exif[0x010F] = "Canon"                            # Make
    exif[0x0110] = "Canon EOS R6"                     # Model
    exif[0x0131] = "Adobe Photoshop 25.0 (Windows)"   # Software
    exif[0x0132] = "2026:11:20 10:12:33"              # DateTime
    im.save(os.path.join(S, "forged_clone.jpg"), quality=94,
            subsampling=0, exif=exif)
    print("forged_clone.jpg GT source =", (690, 130, 900, 260), "target =", box)


if __name__ == "__main__":
    clean_ai()
    splice()
    clone()
