# -*- coding: utf-8 -*-
"""
probe_ai.py —— 特征判别力探针

回答一个问题：我们的手工特征里，到底哪些真的能分开 AI 图和真图？
而且——JPEG 重压缩把它们毁掉了多少？

做法：对每个特征算单特征 AUC（Mann-Whitney 秩统计），
比较「真图 vs AI原图(PNG)」和「真图 vs AI压缩图(JPEG)」两组。
"""

import os
import sys
import glob
import random
import numpy as np

import fsig

random.seed(7)


def auc(pos, neg):
    """Mann-Whitney U 转 AUC，不需要 sklearn。"""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) < 3 or len(neg) < 3:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(len(allv), dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    # 处理并列：取平均秩
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(cnt))
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    rp = ranks[:len(pos)].sum()
    u = rp - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def take(group, n, seed=0):
    fs = sorted(group)
    if len(fs) > n:
        rnd = random.Random(seed)
        fs = rnd.sample(fs, n)
    return fs


def load_group(name, files):
    rows = []
    for i, p in enumerate(files):
        try:
            f = fsig.extract(p)
            f["_p"] = p
            rows.append(f)
        except Exception as e:
            print("  跳过 %s (%s)" % (os.path.basename(p), e))
        if (i + 1) % 50 == 0:
            print("  %s %d/%d" % (name, i + 1, len(files)), flush=True)
    print("  %s 完成 %d 张" % (name, len(rows)), flush=True)
    return rows


def main():
    R = "vendor/CocoGlide/real/*.png"
    A = "vendor/AIArt/*"

    groups = {}
    groups["real"] = take(glob.glob(R), 120, 1)

    ai_all = glob.glob(A)
    ai_png, ai_jpg = [], []
    from PIL import Image
    for p in ai_all:
        try:
            fmt = Image.open(p).format
        except Exception:
            continue
        if fmt == "PNG":
            ai_png.append(p)
        else:
            ai_jpg.append(p)
    groups["aiP"] = take(ai_png, 100, 2)
    groups["aiJ"] = take(ai_jpg, 120, 3)

    groups["wx"] = take(glob.glob("samples/eval/real_wx/*"), 41, 4)
    groups["hd"] = glob.glob("samples/eval/real_pair/*")

    data = {}
    for k, v in groups.items():
        print("[%s] %d 张" % (k, len(v)))
        data[k] = load_group(k, v)

    # ---------------- 逐特征 AUC ----------------
    print("\n" + "=" * 78)
    print("单特征判别力（AUC，0.5=瞎猜，1.0=完美）")
    print("=" * 78)
    print("%-14s %8s %8s %8s %8s" % ("特征", "真vsAI原图", "真vsAI压缩", "真vs微信", "方向"))
    lines = []
    rec = []
    for k in fsig.KEYS:
        p_ai = [r[k] for r in data["aiP"]]
        j_ai = [r[k] for r in data["aiJ"]]
        re_ = [r[k] for r in data["real"]]
        wx = [r[k] for r in data["wx"]]
        a1 = auc(p_ai, re_)
        a2 = auc(j_ai, re_)
        a3 = auc(wx, re_)
        d = "AI更大" if (np.nanmean(p_ai) > np.nanmean(re_)) else "AI更小"
        print("%-14s %8.3f %8.3f %8.3f   %s" % (k, a1, a2, a3, d))
        rec.append((k, a1, a2, a3))
        lines.append("%s,%.4f,%.4f,%.4f" % (k, a1, a2, a3))

    print("\n---- 排序：按「真vsAI原图」的偏离度 |AUC-0.5|")
    for k, a1, a2, a3 in sorted(rec, key=lambda x: -abs(x[1] - 0.5))[:12]:
        print("  %-14s %.3f" % (k, a1))

    print("\n---- 排序：按「真vsAI压缩」的偏离度")
    for k, a1, a2, a3 in sorted(rec, key=lambda x: -abs(x[2] - 0.5))[:12]:
        print("  %-14s %.3f" % (k, a2))

    # ---------------- 分组均值 ----------------
    print("\n" + "=" * 78)
    print("分组中位数")
    print("=" * 78)
    print("%-14s %10s %10s %10s %10s" % ("特征", "real", "aiP(PNG)", "aiJ(JPEG)", "wx"))
    for k in fsig.KEYS:
        row = []
        for g in ("real", "aiP", "aiJ", "wx"):
            v = [r[k] for r in data[g]]
            row.append(np.median(v) if v else float("nan"))
        print("%-14s %10.4f %10.4f %10.4f %10.4f" % (k, row[0], row[1], row[2], row[3]))

    with open("out/probe_auc.csv", "w", encoding="utf-8") as fh:
        fh.write("feature,auc_png,auc_jpeg,auc_wx\n")
        fh.write("\n".join(lines))
    print("\n已写 out/probe_auc.csv")


if __name__ == "__main__":
    main()
