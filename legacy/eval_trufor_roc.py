# -*- coding: utf-8 -*-
"""
eval_trufor_roc.py —— 篡改检测的真实工作点

CocoGlide 提供 512 组严格配对样本：同一张 COCO 图，real 是原图，
forge 是 GLIDE 局部重绘版，连分辨率、压缩史、EXIF 都一致。
这是整个项目里唯一没有来源混淆的实验，结论可以直接信。

输出：不同误报率下的召回率，以及检出时的定位精度（IoU）。
"""

import csv
import numpy as np


def roc(scores, labels, thrs):
    """labels: 1=篡改 0=真图"""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    out = []
    for t in thrs:
        pred = scores >= t
        tp = (pred & (labels == 1)).sum()
        fp = (pred & (labels == 0)).sum()
        out.append((t, tp / max(1, (labels == 1).sum()), fp / max(1, (labels == 0).sum())))
    return out


def main():
    rows = list(csv.DictReader(open("out/eval_full512.csv", encoding="utf-8")))
    tf, lab, iou = [], [], []
    for r in rows:
        try:
            v = float(r["tf"])
        except (ValueError, TypeError):
            continue
        if not np.isfinite(v):
            continue
        tf.append(v)
        lab.append(1 if r["class"] == "forge" else 0)
        try:
            iou.append(float(r["iou"]))
        except (ValueError, TypeError):
            iou.append(float("nan"))
    tf = np.array(tf); lab = np.array(lab); iou = np.array(iou)
    print("样本 %d 条：篡改 %d，真图 %d" % (len(lab), (lab == 1).sum(), (lab == 0).sum()))

    print("\n---- TruFor 整图分数的分布")
    print("  真图   min %.3f  中位 %.3f  p90 %.3f  max %.3f"
          % (tf[lab == 0].min(), np.median(tf[lab == 0]),
             np.percentile(tf[lab == 0], 90), tf[lab == 0].max()))
    print("  篡改图 min %.3f  中位 %.3f  p90 %.3f  max %.3f"
          % (tf[lab == 1].min(), np.median(tf[lab == 1]),
             np.percentile(tf[lab == 1], 90), tf[lab == 1].max()))

    print("\n---- 工作点（定位 IoU 只统计被判为篡改且确实篡改的样本）")
    print("%8s %10s %9s %9s %12s" % ("阈值", "误报率", "召回率", "命中数", "命中样本均IoU"))
    for t, rec, fpr in roc(tf, lab, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]):
        hit = (tf >= t) & (lab == 1)
        ni = np.nanmean(iou[hit]) if hit.sum() else float("nan")
        print("%8.2f %9.1f%% %8.1f%% %9d %12.3f"
              % (t, fpr * 100, rec * 100, hit.sum(), ni))

    print("\n---- 按固定误报率反查阈值（实用视角）")
    print("%10s %9s %9s %8s %12s" % ("目标误报", "阈值", "实际召回", "漏检", "均IoU"))
    for target in (0.01, 0.02, 0.05, 0.10):
        thr = np.quantile(tf[lab == 0], 1 - target)
        pred = tf >= thr
        rec = (pred & (lab == 1)).sum() / (lab == 1).sum()
        fpr = (pred & (lab == 0)).sum() / (lab == 0).sum()
        hit = pred & (lab == 1)
        ni = np.nanmean(iou[hit]) if hit.sum() else float("nan")
        print("%9.1f%% %9.3f %8.1f%% %8d %12.3f"
              % (target * 100, thr, rec * 100, (lab == 1).sum() - hit.sum(), ni))

    # 定位质量：只在被正确检出的样本上
    ok = (lab == 1) & np.isfinite(iou)
    print("\n---- 定位精度（全部篡改图上的 IoU 分布）")
    v = iou[ok]
    print("  平均 %.3f  中位 %.3f  >=0.3 占 %.1f%%  >=0.5 占 %.1f%%"
          % (np.nanmean(v), np.nanmedian(v),
             (v >= 0.3).mean() * 100, (v >= 0.5).mean() * 100))


if __name__ == "__main__":
    main()
