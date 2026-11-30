# -*- coding: utf-8 -*-
"""
eval_trufor_full.py —— TruFor 在全量 512 对 CocoGlide 上的原尺度评测

尺度扫描（eval_trufor_scale.py）已经确认：TruFor 在 256 原生尺度最好，
放大输入只会变差。所以全量评测就固定 scale=1.0，把样本量从 70 对扩到 512 对，
让 AUC / 召回 / IoU 三个数站得住。

逐条写 CSV，中断不丢结果，重跑自动续。
"""

import csv
import glob
import os

import numpy as np
from PIL import Image

import _bootstrap  # noqa: F401  把仓库根加入 sys.path
from aiforensic.config import AIART, COCOGLIDE, EVAL_SET, RUNS
from aiforensic import trufor as TR

OUT = str(RUNS / "trufor_full.csv")
BASE = 256


def iou(pred, gt):
    inter = int(np.logical_and(pred, gt).sum())
    uni = int(np.logical_or(pred, gt).sum())
    return (inter / uni) if uni else 0.0


def stems():
    real = {os.path.basename(p): p for p in glob.glob(str(COCOGLIDE["real"] / "*.png"))}
    fake = {os.path.basename(p): p for p in glob.glob(str(COCOGLIDE["fake"] / "*.png"))}
    return [(s, real[s], fake[s]) for s in sorted(set(real) & set(fake))]


def stats(real, fake):
    real = np.asarray(real, float)
    fake = np.asarray(fake, float)
    a = np.concatenate([fake, real])
    rk = np.empty(len(a))
    rk[np.argsort(a)] = np.arange(1, len(a) + 1)
    _, inv, c = np.unique(a, return_inverse=True, return_counts=True)
    if (c > 1).any():
        s = np.zeros(len(c))
        np.add.at(s, inv, rk)
        rk = (s / c)[inv]
    auc = ((rk[:len(fake)].sum() - len(fake) * (len(fake) + 1) / 2)
           / (len(fake) * len(real)))
    return (float(auc),
            float((fake >= np.quantile(real, 0.95)).mean()),
            float((fake >= np.quantile(real, 0.99)).mean()))


def main():
    pairs = stems()
    done = set()
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT, encoding="utf-8")):
            done.add((r["stem"], r["class"]))
        print("已有 %d 条缓存" % len(done), flush=True)

    new = not os.path.exists(OUT)
    fh = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(fh)
    if new:
        w.writerow(["stem", "class", "score", "iou"])

    total = len(pairs) * 2
    k = 0
    for stem, rp, fp in pairs:
        mask = np.asarray(Image.open(
            str(COCOGLIDE["mask"] / stem)).convert("L")) > 127
        for cls, path in (("real", rp), ("forge", fp)):
            k += 1
            if (stem, cls) in done:
                continue
            try:
                rgb = np.asarray(Image.open(path).convert("RGB"))
                r = TR.predict(rgb, size_limit=10 ** 9)
                m = r["map"]
                if m.shape[0] != BASE:
                    import cv2
                    m = cv2.resize(m, (BASE, BASE), interpolation=cv2.INTER_LINEAR)
                mi = iou(m > 0.5, mask) if cls == "forge" else ""
            except Exception as e:
                print("  失败 %s %s: %s" % (stem, cls, str(e)[:60]), flush=True)
                continue
            w.writerow([stem, cls, r["score"], mi])
            fh.flush()
            if k % 40 == 0:
                print("  %d/%d" % (k, total), flush=True)
    fh.close()

    rows = list(csv.DictReader(open(OUT, encoding="utf-8")))
    real = [float(r["score"]) for r in rows if r["class"] == "real"]
    fake = [float(r["score"]) for r in rows if r["class"] == "forge"]
    auc, r5, r1 = stats(real, fake)
    ious = [float(r["iou"]) for r in rows
            if r["class"] == "forge" and r["iou"] not in ("", None)]
    hit = [x for x in ious if x > 0]
    print("\n" + "=" * 70, flush=True)
    print("TruFor 全量评测（CocoGlide 512 对，原生 256 尺度）", flush=True)
    print("  样本        %d 对（真 %d / 篡改 %d）" % (min(len(real), len(fake)),
                                                    len(real), len(fake)), flush=True)
    print("  AUC         %.4f" % auc, flush=True)
    print("  召回@5%%误报  %.1f%%" % (r5 * 100), flush=True)
    print("  召回@1%%误报  %.1f%%" % (r1 * 100), flush=True)
    if ious:
        print("  IoU 全部均值 %.3f   命中(IoU>0)均值 %.3f   命中率 %.1f%%"
              % (float(np.mean(ious)), float(np.mean(hit)) if hit else 0,
                 100.0 * len(hit) / len(ious)), flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
