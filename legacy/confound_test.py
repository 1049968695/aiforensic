# -*- coding: utf-8 -*-
"""
confound_test.py —— 混杂因素实锤实验

前面的模型在三类真实照片上全军覆没（误报 74%~100%）。
怀疑模型真正依赖的是「分辨率 / 清晰度」而不是「AI 性」。

判定方法：拿同一批 CocoGlide 真图（模型原本判对的），
只做一件事——LANCZOS 放大到 1024（对齐 AIArt 的分辨率中位数），
然后喂给同一个模型。
  · 如果模型改判成 AI —— 它认的是分辨率，不是 AI。
  · 如果仍然判成真图 —— 说明分辨率不是主因，得另找。
完全不改内容、不改语义、不加任何生成痕迹。
"""

import csv
import json
import os
import numpy as np
from PIL import Image

import fsig
import train_ai as T

TMP = "out/_confound"


def main():
    model = json.load(open("out/ai_model.json", encoding="utf-8"))
    cols = model["features"]
    st = {c: (model["stats"][c][0], model["stats"][c][1], c in T.LOGY) for c in cols}
    w = np.array(model["w"])
    b = model["b"]

    def score(path):
        f = fsig.extract(path)
        x = np.array([[f.get(c, np.nan) for c in cols]], float)
        return float(T.predict(T.apply_stats(x, cols, st), w, b)[0])

    if not os.path.isdir(TMP):
        os.makedirs(TMP)

    import glob
    srcs = sorted(glob.glob("vendor/CocoGlide/real/*.png"))[:60]
    ai = sorted(glob.glob("vendor/AIArt/*"))[:60]

    res = {"真图 原样": [], "真图 放大1024": [], "真图 放大1024+q80": [],
           "AI 原样": [], "AI 缩到512": []}

    for p in srcs:
        base = os.path.basename(p)
        im = Image.open(p).convert("RGB")

        res["真图 原样"].append(score(p))

        up = os.path.join(TMP, "up_" + base)
        im.resize((1024, 1024), Image.LANCZOS).save(up)
        res["真图 放大1024"].append(score(up))

        upj = os.path.join(TMP, "upj_" + base.replace(".png", ".jpg"))
        Image.open(up).save(upj, "JPEG", quality=80)
        res["真图 放大1024+q80"].append(score(upj))

    for p in ai:
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            continue
        res["AI 原样"].append(score(p))
        dn = os.path.join(TMP, "dn_%s.png" % abs(hash(p)))
        im.resize((512, 512), Image.LANCZOS).save(dn)
        res["AI 缩到512"].append(score(dn))

    print("=" * 66)
    print("同一批图，只改分辨率，看看模型判什么")
    print("=" * 66)
    print("%-22s %6s %8s %8s %8s" % ("条件", "张数", "中位分", "判为AI%", "均值"))
    for k, v in res.items():
        v = np.array(v)
        print("%-22s %6d %8.3f %7.1f%% %8.3f" % (
            k, len(v), np.median(v), (v >= 0.5).mean() * 100, v.mean()))

    print("\n判读：")
    a = np.array(res["真图 原样"]); c = np.array(res["真图 放大1024"])
    if len(a) and len(c):
        print("  真图原样 -> 放大 1024 后，AI 判定率从 %.0f%% 变成 %.0f%%"
              % ((a >= 0.5).mean() * 100, (c >= 0.5).mean() * 100))
    d = np.array(res["AI 原样"]); e = np.array(res["AI 缩到512"])
    if len(d) and len(e):
        print("  AI原样 -> 缩到 512 后，AI 判定率从 %.0f%% 变成 %.0f%%"
              % ((d >= 0.5).mean() * 100, (e >= 0.5).mean() * 100))


if __name__ == "__main__":
    main()
