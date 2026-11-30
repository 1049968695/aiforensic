# -*- coding: utf-8 -*-
"""
eval_fuse.py —— 融合打分的最终评测与阈值标定

读 out/eval_hf.csv（已经跑过的原始概率），算几何均值融合的完整表现，
并把推荐阈值写进 out/ai_fuse.json 供主程序读取。

之所以在这上面标定阈值而不是拍 0.5：
  真实照片的误报代价比漏检高得多（把用户自己的照片说成 AI 生成，比漏掉一张更糟），
  所以要按「目标误报率」反查阈值。
"""

import _bootstrap  # noqa: F401  把仓库根加入 sys.path
from aiforensic.config import AIART, COCOGLIDE, EVAL_SET, RUNS
import csv
import json
import collections
import numpy as np

TARGET_FPR = 0.05          # 对真实照片的允许误报率上限


def auc(pos, neg):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    a = np.concatenate([pos, neg])
    r = np.empty(len(a)); r[a.argsort()] = np.arange(1, len(a) + 1)
    _, inv, c = np.unique(a, return_inverse=True, return_counts=True)
    if (c > 1).any():
        s = np.zeros(len(c)); np.add.at(s, inv, r); r = (s / c)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    d = collections.defaultdict(dict)
    for r in csv.DictReader(open(RUNS / "eval_hf.csv", encoding="utf-8")):
        k = (r["group"], r["file"])
        d[k][r["model"]] = float(r["p_ai"])
        d[k]["label"] = int(r["label"])

    fused = {}
    for k, v in d.items():
        if "ateeqq" not in v or "swin" not in v:
            continue
        fused[k] = (max(v["ateeqq"], 1e-6) * max(v["swin"], 1e-6)) ** 0.5

    groups = sorted({k[0] for k in fused})
    lab = {g: next(v["label"] for k, v in d.items() if k[0] == g) for g in groups}

    posg = {g: [fused[k] for k in fused if k[0] == g and lab[g] == 1] for g in groups}
    negg = {g: [fused[k] for k in fused if k[0] == g and lab[g] == 0] for g in groups}

    print("=" * 70)
    print("融合打分（几何均值）分组表现")
    print("=" * 70)
    print("%-8s %5s %8s %8s %10s %s" % ("组", "张数", "中位", "p90", ">=0.5 占比", "性质"))
    for g in groups:
        allv = np.array(posg[g] + negg[g])
        print("%-8s %5d %8.3f %8.3f %9.1f%% %s"
              % (g, len(allv), np.median(allv), np.percentile(allv, 90),
                 (allv >= 0.5).mean() * 100, "AI" if lab[g] else "真图"))

    pos = np.concatenate([np.array(v) for v in posg.values() if v])
    neg = np.concatenate([np.array(v) for v in negg.values() if v])
    print("\nAI(x%d) vs 真实照片(x%d)  AUC = %.4f" % (len(pos), len(neg), auc(pos, neg)))

    # 按真实照片反查阈值
    thr = float(np.quantile(neg, 1 - TARGET_FPR))
    print("\n---- 按目标误报率标定（真实照片合计 %d 张）" % len(neg))
    print("%10s %9s %9s %9s" % ("目标误报", "阈值", "实测误报", "AI召回"))
    cal = {}
    for f in (0.01, 0.02, 0.05, 0.10):
        t = float(np.quantile(neg, 1 - f))
        cal[f] = t
        print("%9.1f%% %9.4f %8.1f%% %8.1f%%"
              % (f * 100, t, (neg >= t).mean() * 100, (pos >= t).mean() * 100))

    print("\n推荐阈值 %.4f（对应真实照片误报 %.0f%%）" % (thr, TARGET_FPR * 100))
    print("  在该阈值下：AI 检出 %.1f%%" % ((pos >= thr).mean() * 100))

    # 各组在推荐阈值下的表现
    print("\n---- 推荐阈值下逐组表现")
    for g in groups:
        v = np.array(posg[g] + negg[g])
        print("  %-8s %-6s %5.1f%% 被判为 AI" % (g, "AI" if lab[g] else "真图",
                                                (v >= thr).mean() * 100))

    json.dump({"threshold": thr, "target_fpr": TARGET_FPR,
               "auc": auc(pos, neg),
               "calibration": {str(k): v for k, v in cal.items()}},
              open(RUNS / "ai_fuse.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已写", RUNS / "ai_fuse.json")


if __name__ == "__main__":
    main()
