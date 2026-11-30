# -*- coding: utf-8 -*-
"""
eval_trufor_scale.py —— TruFor 输入尺度扫描

动机：`trufor_runner.predict` 里的 size_limit 只做**缩小**
（s = min(1.0, size_limit / max(h, w))）。而 CocoGlide 样本是 256×256，
所以 aiforensic 里设的 1600 从来没生效过 —— 对它而言所有 ≥256 的设定完全等价。

真正的变量是把输入**放大**再喂进去。TruFor 论文在 512 附近的尺度上训练，
256 的输入可能让它的感受野/Noiseprint 提取都工作在非最优区间。

测 1.0 / 1.5 / 2.0 / 3.0 四档（256 / 384 / 512 / 768），看：
  · 整图篡改分数 AUC（判"改没改过"）
  · 固定误报下的召回
  · 像素级定位 IoU（判"改在哪儿"）

逐条写 CSV，中断不丢结果。
"""

import csv
import glob
import os
import sys
import numpy as np
import cv2
from PIL import Image

import _bootstrap  # noqa: F401  把仓库根加入 sys.path
from aiforensic.config import AIART, COCOGLIDE, EVAL_SET, RUNS
from aiforensic import trufor as TR

OUT = str(RUNS / "trufor_scale.csv")
SCALES = [1.0, 1.5, 2.0, 3.0]
BASE = 256


def iou(pred, gt):
    inter = int(np.logical_and(pred, gt).sum())
    uni = int(np.logical_or(pred, gt).sum())
    return (inter / uni) if uni else 0.0


def stems():
    real = {os.path.basename(p): p for p in glob.glob(str(COCOGLIDE["real"] / "*.png"))}
    fake = {os.path.basename(p): p for p in glob.glob(str(COCOGLIDE["fake"] / "*.png"))}
    common = sorted(set(real) & set(fake))
    return [(s, real[s], fake[s]) for s in common]


def run_one(path, scale):
    rgb = np.asarray(Image.open(path).convert("RGB"))
    if scale != 1.0:
        h = int(round(rgb.shape[0] * scale))
        rgb = cv2.resize(rgb, (h, h), interpolation=cv2.INTER_CUBIC)
    r = TR.predict(rgb, size_limit=10 ** 9)      # 关掉内部缩小
    m = r["map"]
    if m.shape[0] != BASE:
        m = cv2.resize(m, (BASE, BASE), interpolation=cv2.INTER_LINEAR)
    return r["score"], m


def main():
    n = 70
    if "--pairs" in sys.argv:
        n = int(sys.argv[sys.argv.index("--pairs") + 1])

    pairs = stems()[:n]
    done = set()
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT, encoding="utf-8")):
            done.add((r["stem"], r["class"], float(r["scale"])))
        print("已有 %d 条缓存" % len(done))

    new = not os.path.exists(OUT)
    fh = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(fh)
    if new:
        w.writerow(["stem", "class", "scale", "score", "iou"])

    total = len(pairs) * 2 * len(SCALES)
    k = 0
    for stem, rp, fp in pairs:
        mask = np.asarray(Image.open(
            str(COCOGLIDE["mask"] / stem)).convert("L")) > 127
        for cls, path in (("real", rp), ("forge", fp)):
            for sc in SCALES:
                k += 1
                if (stem, cls, sc) in done:
                    continue
                try:
                    score, m = run_one(path, sc)
                    mi = iou(m > 0.5, mask) if cls == "forge" else ""
                except Exception as e:
                    print("  失败 %s %s %.1f: %s" % (stem, cls, sc, str(e)[:60]))
                    continue
                w.writerow([stem, cls, sc, score, mi])
                fh.flush()
                if k % 20 == 0:
                    print("  %d/%d" % (k, total), flush=True)
    fh.close()
    summarize()


def _stats(real, fake):
    """real/fake 都是分数数组；返回 AUC、5% 误报召回、1% 误报召回。"""
    real = np.asarray(real, float)
    fake = np.asarray(fake, float)
    if len(real) < 5 or len(fake) < 5:
        return float("nan"), float("nan"), float("nan")
    a = np.concatenate([fake, real])
    rk = np.empty(len(a)); rk[np.argsort(a)] = np.arange(1, len(a) + 1)
    _, inv, c = np.unique(a, return_inverse=True, return_counts=True)
    if (c > 1).any():
        s = np.zeros(len(c)); np.add.at(s, inv, rk); rk = (s / c)[inv]
    auc = (rk[:len(fake)].sum() - len(fake) * (len(fake) + 1) / 2) / (len(fake) * len(real))
    return (float(auc),
            float((fake >= np.quantile(real, 0.95)).mean()),
            float((fake >= np.quantile(real, 0.99)).mean()))


def summarize():
    rows = list(csv.DictReader(open(OUT, encoding="utf-8")))
    print("\n" + "=" * 78)
    print("TruFor 输入尺度扫描（CocoGlide 严格配对样本）")
    print("=" * 78)
    print("%6s %8s %8s %12s %10s %9s" % (
        "倍数", "输入边长", "AUC", "召回@5%误报", "召回@1%", "命中IoU"))
    for sc in SCALES:
        sub = [r for r in rows if float(r["scale"]) == sc]
        real = [float(r["score"]) for r in sub if r["class"] == "real"]
        fake = [float(r["score"]) for r in sub if r["class"] == "forge"]
        auc, r5, r1 = _stats(real, fake)
        if auc != auc:
            continue
        ious = [float(r["iou"]) for r in sub
                if r["class"] == "forge" and r["iou"] not in ("", None)]
        print("%6.1f %8d %8.3f %11.1f%% %9.1f%% %9.3f"
              % (sc, int(BASE * sc), auc, r5 * 100, r1 * 100,
                 float(np.mean(ious)) if ious else float("nan")))

    # ---- 多尺度平均：所有尺度都跑过的样本才参与，避免样本不同导致不可比
    per = {}
    for r in rows:
        per.setdefault((r["stem"], r["class"]), {})[float(r["scale"])] = float(r["score"])
    full = {k: v for k, v in per.items() if len(v) == len(SCALES)}
    nreal = sum(1 for k in full if k[1] == "real")
    nfake = sum(1 for k in full if k[1] == "forge")
    if nreal >= 10 and nfake >= 10:
        print("\n---- 多尺度分数平均（同样本 %d 对）" % min(nreal, nfake))
        real = [float(np.mean(list(v.values()))) for k, v in full.items() if k[1] == "real"]
        fake = [float(np.mean(list(v.values()))) for k, v in full.items() if k[1] == "forge"]
        auc, r5, r1 = _stats(real, fake)
        print("  AUC %.3f  召回@5%% %.1f%%  召回@1%% %.1f%%"
              % (auc, r5 * 100, r1 * 100))
    else:
        print("\n（多尺度平均样本不足，跳过）")


if __name__ == "__main__":
    main()
