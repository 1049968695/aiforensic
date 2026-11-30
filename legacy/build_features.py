# -*- coding: utf-8 -*-
"""
build_feats.py —— 全量特征缓存

为什么先缓存：特征提取慢（0.3~0.5 s/张），而调模型要反复跑几十次。
先把 (路径, 标签, 组别, 变体, 26 个特征) 落成 CSV，之后训练只用读表。

关键设计——变体（variant）：
  raw   原样
  q80   JPEG q=80 重编码
  q80s  JPEG q=80 + 短边缩到 1024（模拟微信/社交平台）
同一张图的所有变体在交叉验证时必须待在同一折里，否则属于数据泄漏。
"""

import os
import csv
import glob
import random

from PIL import Image

import fsig

random.seed(2026)
OUT = "out/features.csv"

JOBS = [
    # (组名, 标签, 通配符, 取样上限)
    ("coco",   0, "vendor/CocoGlide/real/*.png", 300),
    ("phone",  0, "samples/eval/real_pair/*",     None),
    ("phone",  0, "samples/eval/real_hd/*",       None),
    ("wx",     0, "samples/eval/real_wx/*",       None),
    ("aiart",  1, "vendor/AIArt/*",               None),
    ("glide",  1, "vendor/CocoGlide/fake/*.png",  150),
]

VARIANTS = ["raw", "q80", "q80s"]
TMP = "out/_feat_tmp"


def make_variant(src, base, tag):
    """按变体生成待分析文件；raw 直接用原文件。"""
    im = Image.open(src).convert("RGB")
    if tag == "q80":
        out = os.path.join(TMP, "%s_q80.jpg" % base)
        im.save(out, "JPEG", quality=80)
        return out
    if tag == "q80s":
        w, h = im.size
        s = 1024.0 / min(w, h)
        if s < 1:
            im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
        out = os.path.join(TMP, "%s_q80s.jpg" % base)
        im.save(out, "JPEG", quality=80)
        return out
    return src


def main():
    os.makedirs(TMP, exist_ok=True)
    rows = []
    for group, label, pat, cap in JOBS:
        files = sorted(glob.glob(pat))
        if cap and len(files) > cap:
            files = random.sample(files, cap)
        print("[%s] %d 张" % (group, len(files)), flush=True)
        for i, src in enumerate(files):
            base = "%s_%04d" % (group, i)
            for tag in VARIANTS:
                try:
                    p = make_variant(src, base, tag)
                    f = fsig.extract(p)
                except Exception as e:
                    print("  跳过 %s %s: %s" % (os.path.basename(src), tag, e))
                    continue
                rec = {"group": group, "label": label, "variant": tag,
                       "base": base, "path": os.path.basename(src)}
                for k in fsig.KEYS:
                    rec[k] = f[k]
                rows.append(rec)
            if (i + 1) % 25 == 0:
                print("  %d/%d" % (i + 1, len(files)), flush=True)

    cols = ["group", "label", "variant", "base", "path"] + fsig.KEYS
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\n共 %d 条 -> %s" % (len(rows), OUT))


if __name__ == "__main__":
    main()
