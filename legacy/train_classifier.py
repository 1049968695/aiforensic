# -*- coding: utf-8 -*-
"""
train_ai.py —— AI / 真图判别模型

三个必须守住的原则：

1. **不用压缩代理特征**。dqs、blk、rgb 通道相关这些在对齐实验里 AUC 看着漂亮，
   但它们测的是"这张图被压得多狠"，不是"是不是 AI"。真实用户给的是各种质量的
   JPEG，这类特征一换质量就翻车。所以默认排除，只留方向在 raw/q80/q80s 三档
   都一致的物理量。

2. **按图分组交叉验证**。同一张图的 raw/q80/q80s 三个变体是高度相关的，
   随机分折会把变体分到训练集和验证集两边，AUC 虚高。这里按 base id 分折。

3. **训练集和测试集的处理链必须一致**。训练时每个变体都参与，
   逼模型去找压缩不变的东西；如果只喂 raw，模型会学"PNG vs JPEG"。
"""

import os
import csv
import json
import sys
import numpy as np

CSV = "out/features.csv"

# 压缩不变、物理意义明确的特征
SAFE = ["hf", "uhf", "nyq", "peak", "peak_f", "flat",
        "kurt", "noise", "noise_lo", "acv1", "hf_per_noise"]

# 压缩代理——只用于对照实验，不进模型
LEAKY = ["dqs", "dqt_n", "blk", "rg", "gb", "rb", "ch_sig_cv"]

# 偏态明显、先取对数的特征
LOGY = {"hf", "uhf", "nyq", "peak", "flat", "kurt", "noise", "noise_lo",
        "hf_per_noise"}

CV_FOLDS = 5
L2 = 0.8
ITERS = 4000
LR = 0.05


# ---------------------------------------------------------------- 数据

def load():
    with open(CSV, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["label"] = int(r["label"])
        for k in set(SAFE) | set(LEAKY):
            if k in r:
                try:
                    r[k] = float(r[k])
                except (TypeError, ValueError):
                    r[k] = float("nan")
    return rows


def prep_matrix(rows, cols):
    X = np.array([[r.get(c, np.nan) for c in cols] for r in rows], dtype=float)
    return X


def fit_transform_stats(X, cols):
    """无监督的稳健标准化参数：中位数 + IQR。只用特征分布，不碰标签。"""
    stats = {}
    for j, c in enumerate(cols):
        v = X[:, j].copy()
        if c in LOGY:
            v = np.log1p(np.clip(v, 0, None))
        v = v[np.isfinite(v)]
        if len(v) == 0:
            stats[c] = (0.0, 1.0, c in LOGY)
            continue
        med = float(np.median(v))
        q75, q25 = np.percentile(v, [75, 25])
        scale = float(q75 - q25)
        if scale < 1e-9:
            scale = float(np.std(v)) or 1.0
        stats[c] = (med, scale, c in LOGY)
    return stats


def apply_stats(X, cols, stats):
    Z = np.empty_like(X)
    for j, c in enumerate(cols):
        med, scale, logy = stats[c]
        v = X[:, j].copy()
        if logy:
            v = np.log1p(np.clip(v, 0, None))
        v = (v - med) / scale
        v[~np.isfinite(v)] = 0.0
        Z[:, j] = np.clip(v, -3.5, 3.5)
    return Z


# ---------------------------------------------------------------- 模型

def fit_logreg(X, y, l2=L2, iters=ITERS, lr=LR):
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    mw = np.zeros(d); vw = np.zeros(d)
    mb = vb = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for t in range(1, iters + 1):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = (p - y) / n
        gw = X.T @ g + l2 * w / n
        gb = g.sum()
        mw = beta1 * mw + (1 - beta1) * gw
        vw = beta2 * vw + (1 - beta2) * gw * gw
        mb = beta1 * mb + (1 - beta1) * gb
        vb = beta2 * vb + (1 - beta2) * gb * gb
        mhw = mw / (1 - beta1 ** t); vhw = vw / (1 - beta2 ** t)
        mhb = mb / (1 - beta1 ** t); vhb = vb / (1 - beta2 ** t)
        w -= lr * mhw / (np.sqrt(vhw) + eps)
        b -= lr * mhb / (np.sqrt(vhb) + eps)
    return w, b


def predict(X, w, b):
    return 1.0 / (1.0 + np.exp(-np.clip(X @ w + b, -30, 30)))


def auc(pos, neg):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]; neg = neg[np.isfinite(neg)]
    if len(pos) < 3 or len(neg) < 3:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = np.empty(len(allv))
    ranks[allv.argsort()] = np.arange(1, len(allv) + 1)
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        s = np.zeros(len(cnt)); np.add.at(s, inv, ranks)
        ranks = (s / cnt)[inv]
    u = ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def recall_at_fpr(pos, neg, fpr):
    """在给定误报率下能抓到多少。"""
    thr = np.quantile(neg, 1 - fpr) if len(neg) else 0.5
    return float((np.asarray(pos) >= thr).mean()), float(thr)


# ---------------------------------------------------------------- 主流程

def main():
    cols = SAFE
    if "--leaky" in sys.argv:
        cols = SAFE + LEAKY
        print("!! 对照组：混入压缩代理特征（结果会虚高，仅供对照）\n")

    rows = load()
    print("样本 %d 条" % len(rows))
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    for g, v in groups.items():
        print("  %-8s %4d 条  (%d 张图)" % (g, len(v), len({x["base"] for x in v})))

    # 训练只用 coco(真) + aiart(AI)；glide/phone/wx 留作外部检验
    train = [r for r in rows if r["group"] in ("coco", "aiart")]
    train = [r for r in train if all(np.isfinite(r.get(c, np.nan)) for c in cols)]
    print("\n训练集 %d 条" % len(train))

    bases = sorted({r["base"] for r in train})
    # 按类别分层，把图打散后轮流分折
    ai_b = [b for b in bases if any(r["base"] == b and r["label"] == 1 for r in train)]
    re_b = [b for b in bases if any(r["base"] == b and r["label"] == 0 for r in train)]
    rng = np.random.RandomState(0)
    rng.shuffle(ai_b); rng.shuffle(re_b)

    folds = [set() for _ in range(CV_FOLDS)]
    for i, b in enumerate(ai_b):
        folds[i % CV_FOLDS].add(b)
    for i, b in enumerate(re_b):
        folds[i % CV_FOLDS].add(b)

    Xall = prep_matrix(train, cols)
    yall = np.array([r["label"] for r in train], float)
    ball = np.array([r["base"] for r in train])

    oof = np.zeros(len(train))
    for k in range(CV_FOLDS):
        tr = ~np.isin(ball, list(folds[k]))
        te = ~tr
        stats = fit_transform_stats(Xall[tr], cols)
        Ztr = apply_stats(Xall[tr], cols, stats)
        Zte = apply_stats(Xall[te], cols, stats)
        w, b = fit_logreg(Ztr, yall[tr])
        oof[te] = predict(Zte, w, b)

    print("\n---- 交叉验证（按图分组，5 折）")
    a = auc(oof[yall == 1], oof[yall == 0])
    print("  AUC = %.4f" % a)
    for f in (0.01, 0.05, 0.10, 0.20):
        rc, thr = recall_at_fpr(oof[yall == 1], oof[yall == 0], f)
        print("  误报 %4.1f%% 时 召回 %5.1f%%   (阈值 p=%.3f)" % (f * 100, rc * 100, thr))

    print("\n  分变体看：")
    var = np.array([r["variant"] for r in train])
    for v in ("raw", "q80", "q80s"):
        m = var == v
        if m.sum() > 5:
            print("    %-5s AUC=%.3f  召回@5%%FPR=%.3f" % (
                v,
                auc(oof[m & (yall == 1)], oof[m & (yall == 0)]),
                recall_at_fpr(oof[m & (yall == 1)], oof[m & (yall == 0)], 0.05)[0]))

    # 全量重训，得到最终系数
    stats = fit_transform_stats(Xall, cols)
    Z = apply_stats(Xall, cols, stats)
    w, b = fit_logreg(Z, yall)

    # 外部检验
    print("\n---- 外部检验（从未参与训练）")
    for g in ("phone", "wx", "glide"):
        sub = [r for r in rows if r["group"] == g
               and all(np.isfinite(r.get(c, np.nan)) for c in cols)]
        if len(sub) < 3:
            print("  %-6s 样本不足" % g)
            continue
        Xg = apply_stats(prep_matrix(sub, cols), cols, stats)
        s = predict(Xg, w, b)
        lab = np.array([r["label"] for r in sub])
        if lab.min() == lab.max() == 0:
            print("  %-6s %3d 条  误报率(score>=0.5) %.1f%%   中位分 %.3f  最高 %.3f"
                  % (g, len(s), (s >= 0.5).mean() * 100, np.median(s), s.max()))
        else:
            print("  %-6s %3d 条  检出率(score>=0.5) %.1f%%   中位分 %.3f"
                  % (g, len(s), (s >= 0.5).mean() * 100, np.median(s)))

    # 保存
    model = {
        "features": cols,
        "stats": {c: [float(stats[c][0]), float(stats[c][1])] for c in cols},
        "logy": sorted(LOGY & set(cols)),
        "w": [float(x) for x in w],
        "b": float(b),
        "cv_auc": float(a),
    }
    with open("out/ai_model.json", "w", encoding="utf-8") as fh:
        json.dump(model, fh, ensure_ascii=False, indent=1)

    print("\n---- 最终系数（越大越像 AI）")
    for c, wi in sorted(zip(cols, w), key=lambda x: -abs(x[1])):
        print("  %-14s %+7.3f" % (c, wi))
    print("  截距           %+7.3f" % b)
    print("\n已写 out/ai_model.json")


if __name__ == "__main__":
    main()
