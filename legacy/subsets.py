# -*- coding: utf-8 -*-
"""
subsets.py —— 特征子集消融实验

上一版模型 CV AUC 0.975，但手机原图 100% 误报、微信真图 97.6% 误报。
问题定位在"平滑度类特征"（noise / noise_lo / kurt / hf_per_noise）：
它们把「现代手机降噪」和「社交平台压缩」通通读成「像 AI」。

这个脚本对特征子集做消融，看哪一组既能认出 AI，又不会冤枉真实照片。
外部检验集（phone / wx / glide）全程不参与训练，是唯一有意义的裁判。
"""

import numpy as np
import train_ai as T

SETS = {
    "全部安全特征": T.SAFE,
    "仅频谱形状": ["nyq", "peak", "peak_f", "uhf", "flat", "hf"],
    "频谱+峰度": ["nyq", "peak", "peak_f", "uhf", "flat", "hf", "kurt"],
    "仅平滑度": ["noise", "noise_lo", "kurt", "hf_per_noise"],
    "仅极高频": ["uhf", "nyq"],
    "谱形+方向自相关": ["nyq", "peak", "peak_f", "uhf", "flat", "hf", "acv1"],
    "含压缩代理(对照)": T.SAFE + T.LEAKY,
}


def run(rows, cols, hard_neg=False):
    keep = ("coco", "aiart")
    if hard_neg:
        keep = ("coco", "aiart", "phone", "wx")
    train = [r for r in rows
             if r["group"] in keep and all(np.isfinite(r.get(c, np.nan)) for c in cols)]

    X = T.prep_matrix(train, cols)
    y = np.array([r["label"] for r in train], float)
    b = np.array([r["base"] for r in train])

    bases = sorted(set(b))
    ai_b = [x for x in bases if any(r["base"] == x and r["label"] == 1 for r in train)]
    re_b = [x for x in bases if any(r["base"] == x and r["label"] == 0 for r in train)]
    rs = np.random.RandomState(0)
    rs.shuffle(ai_b); rs.shuffle(re_b)
    folds = [set() for _ in range(5)]
    for i, x in enumerate(ai_b):
        folds[i % 5].add(x)
    for i, x in enumerate(re_b):
        folds[i % 5].add(x)

    oof = np.zeros(len(train))
    for k in range(5):
        tr = ~np.isin(b, list(folds[k]))
        st = T.fit_transform_stats(X[tr], cols)
        w, bb = T.fit_logreg(T.apply_stats(X[tr], cols, st), y[tr])
        oof[~tr] = T.predict(T.apply_stats(X[~tr], cols, st), w, bb)
    a = T.auc(oof[y == 1], oof[y == 0])

    st = T.fit_transform_stats(X, cols)
    w, bb = T.fit_logreg(T.apply_stats(X, cols, st), y)

    ext = {}
    for g in ("phone", "wx", "glide", "coco", "aiart"):
        sub = [r for r in rows if r["group"] == g
               and all(np.isfinite(r.get(c, np.nan)) for c in cols)]
        if len(sub) < 3:
            ext[g] = float("nan")
            continue
        s = T.predict(T.apply_stats(T.prep_matrix(sub, cols), cols, st), w, bb)
        lab = np.array([r["label"] for r in sub])
        ext[g] = float((s >= 0.5).mean()) if lab.max() == 0 else float((s >= 0.5).mean())
    return a, ext, (w, bb, st)


def main():
    rows = T.load()
    print("%-16s %7s %9s %9s %9s %9s" % ("特征集", "CV AUC", "真图误报", "微信误报", "重绘检出", "AI检出"))
    print("-" * 74)
    best = None
    for name, cols in SETS.items():
        a, ext, _ = run(rows, cols)
        print("%-16s %7.3f %8.1f%% %8.1f%% %8.1f%% %8.1f%%" % (
            name, a, ext["phone"] * 100, ext["wx"] * 100,
            ext["glide"] * 100, ext["aiart"] * 100))
        # 选型标准：微信误报 <=10%，真图误报 <=20%，然后比 AI 检出
        ok = ext["phone"] <= 0.20 and ext["wx"] <= 0.10
        if ok and (best is None or ext["aiart"] > best[1]):
            best = (name, ext["aiart"], cols)

    print("\n---- 加入真图难负样本（phone + wx 参与训练）")
    print("%-16s %7s %9s %9s %9s %9s" % ("特征集", "CV AUC", "真图误报", "微信误报", "重绘检出", "AI检出"))
    print("-" * 74)
    for name, cols in SETS.items():
        a, ext, _ = run(rows, cols, hard_neg=True)
        print("%-16s %7.3f %8.1f%% %8.1f%% %8.1f%% %8.1f%%" % (
            name, a, ext["phone"] * 100, ext["wx"] * 100,
            ext["glide"] * 100, ext["aiart"] * 100))
        print("      (此行的 phone/wx 已参与训练，误报率不代表泛化能力)")
        break

    if best:
        print("\n建议保留的特征集：%s  ->  AI 检出 %.1f%%" % (best[0], best[1] * 100))
    else:
        print("\n没有任何特征子集能同时满足「微信/真图误报可接受」和「AI 可检出」。")


if __name__ == "__main__":
    main()
