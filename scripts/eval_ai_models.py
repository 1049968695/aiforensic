# -*- coding: utf-8 -*-
"""
eval_models.py —— 多检测器横评 + 融合搜索

同一套测试集，把手上所有检测器都跑一遍，然后穷举两两/三三融合，
按「固定误报下的召回」排序 —— 不看总准确率，因为冤枉真实照片的代价更高。

硬约束：真实照片（coco / wx / phone）中任何一组误报超过 FP_CAP 的方案直接淘汰，
否则会出现"召回很高但把微信图全判成 AI"这种没法用的结果。

逐条写盘，中途断了不丢已跑完的结果。
"""

import csv
import glob
import itertools
import os
import random
import sys
import numpy as np
from PIL import Image

import _bootstrap  # noqa: F401  把仓库根加入 sys.path
from aiforensic.config import AIART, COCOGLIDE, EVAL_SET, RUNS
from aiforensic import hf_detector as hf_ai

random.seed(11)
OUT = str(RUNS / "eval_models.csv")
FPR = 0.05
FP_CAP = 0.08

MODELS = ["ateeqq", "swin", "sdxl", "aiornot", "swinv2"]
if "--models" in sys.argv:
    MODELS = [m.strip() for m in sys.argv[sys.argv.index("--models") + 1].split(",") if m.strip()]

# 抽样参数：换个 seed / 上限就是一套独立验证集，用来检查阈值是不是过拟合
if "--seed" in sys.argv:
    random.seed(int(sys.argv[sys.argv.index("--seed") + 1]))
CAP_A, CAP_C = 120, 60
if "--caps" in sys.argv:
    a, c = sys.argv[sys.argv.index("--caps") + 1].split(",")
    CAP_A, CAP_C = int(a), int(c)
if "--out" in sys.argv:
    OUT = sys.argv[sys.argv.index("--out") + 1]

GROUPS = [
    ("aiart", 1, CAP_A, str(AIART / "*")),
    ("coco", 0, CAP_C, str(COCOGLIDE["real"] / "*.png")),
    ("wx", 0, None, str(EVAL_SET / "real_wx/*")),
    ("phone", 0, None, str(EVAL_SET / "real_pair/*")),
    ("phone", 0, None, str(EVAL_SET / "real_hd/*")),
]


def auc(pos, neg):
    a = np.concatenate([pos, neg])
    rk = np.empty(len(a)); rk[np.argsort(a)] = np.arange(1, len(a) + 1)
    _, inv, c = np.unique(a, return_inverse=True, return_counts=True)
    if (c > 1).any():
        s = np.zeros(len(c)); np.add.at(s, inv, rk); rk = (s / c)[inv]
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def collect():
    files = []
    for g, lab, cap, pat in GROUPS:
        fs = sorted(glob.glob(pat))
        if cap and len(fs) > cap:
            fs = random.sample(fs, cap)
        files += [(g, lab, f) for f in fs]
    return files


def main():
    files = collect()
    done = {}
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT, encoding="utf-8")):
            done[(r["file"], r["model"])] = float(r["p_ai"])
        print("已有 %d 条缓存" % len(done))

    todo = [(g, l, f, m) for g, l, f in files for m in MODELS
            if (os.path.basename(f), m) not in done]
    print("待跑 %d 次（%d 张图 × %d 模型）" % (len(todo), len(files), len(MODELS)))

    new = not os.path.exists(OUT)
    fh = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(fh)
    if new:
        w.writerow(["group", "label", "file", "model", "p_ai"])

    for i, (g, l, f, m) in enumerate(todo):
        try:
            p = hf_ai.score(f, m)
        except Exception as e:
            print("  跳过 %s %s: %s" % (os.path.basename(f), m, str(e)[:60]))
            continue
        done[(os.path.basename(f), m)] = p
        w.writerow([g, l, os.path.basename(f), m, p])
        fh.flush()
        if (i + 1) % 25 == 0:
            print("  %d/%d" % (i + 1, len(todo)), flush=True)
    fh.close()

    # ---------------- 逐模型
    groups = sorted({g for g, _, _ in files})
    lab = {}
    for g, l, _ in files:
        lab[g] = l

    def vec(m):
        out = {}
        for g, l, f in files:
            k = (os.path.basename(f), m)
            if k in done:
                out.setdefault(g, []).append(done[k])
        return out

    V = {m: vec(m) for m in MODELS}
    print("\n" + "=" * 80)
    print("单模型（阈值取真实照片合计的 95 分位，即 5% 误报）")
    print("=" * 80)
    print("%-9s %8s %10s %8s %8s %8s" % ("模型", "AUC", "aiart召回", "coco", "wx", "phone"))
    for m in MODELS:
        v = V[m]
        if "aiart" not in v:
            continue
        neg = np.concatenate([np.array(v[g]) for g in groups if lab[g] == 0])
        thr = np.quantile(neg, 1 - FPR)
        cells = [np.mean(np.array(v[g]) >= thr) * 100 if g in v else float("nan")
                 for g in ("coco", "wx", "phone")]
        pos = np.array(v["aiart"])
        print("%-9s %8.4f %9.1f%% %7.1f%% %7.1f%% %7.1f%%"
              % (m, auc(pos, neg), (pos >= thr).mean() * 100, *cells))

    # ---------------- 融合搜索
    print("\n" + "=" * 80)
    print("融合搜索（几何均值）　约束：任一组真实照片误报 <= %.0f%%" % (FP_CAP * 100))
    print("=" * 80)
    rows = []
    for k in (2, 3):
        for combo in itertools.combinations(MODELS, k):
            if not all("aiart" in V[m] for m in combo):
                continue
            # 只保留所有模型都有的文件
            common = None
            for g in groups:
                names = [set() for _ in combo]
                for i, m in enumerate(combo):
                    for gg, ll, f in files:
                        if gg == g and (os.path.basename(f), m) in done:
                            names[i].add(os.path.basename(f))
                s = set.intersection(*names) if names else set()
                common = s if common is None else common
            per = {g: [] for g in groups}
            for g, l, f in files:
                b = os.path.basename(f)
                vals = []
                ok = True
                for m in combo:
                    k2 = (b, m)
                    if k2 not in done:
                        ok = False
                        break
                    vals.append(max(done[k2], 1e-6))
                if not ok:
                    continue
                per[g].append(float(np.prod(vals) ** (1.0 / len(vals))))
            if not per["aiart"]:
                continue
            neg = np.concatenate([np.array(per[g]) for g in groups
                                  if lab[g] == 0 and per[g]])
            thr = np.quantile(neg, 1 - FPR)
            worst = max((np.mean(np.array(per[g]) >= thr) if per[g] else 0)
                        for g in groups if lab[g] == 0)
            rec = float((np.array(per["aiart"]) >= thr).mean())
            a = auc(np.array(per["aiart"]), neg)
            rows.append((combo, rec, worst, a, thr, per))

    rows.sort(key=lambda x: -x[1])
    print("%-30s %9s %9s %8s %s" % ("组合", "召回", "最坏误报", "AUC", "可用"))
    for combo, rec, worst, a, thr, per in rows[:14]:
        ok = "√" if worst <= FP_CAP else "×"
        print("%-30s %8.1f%% %8.1f%% %8.3f  %s"
              % ("+".join(combo), rec * 100, worst * 100, a, ok))

    good = [r for r in rows if r[2] <= FP_CAP]
    if good:
        best = good[0]
        print("\n满足约束的最佳组合：%s" % "+".join(best[0]))
        print("  aiart 召回 %.1f%%  AUC %.4f  阈值 %.4f" % (best[1] * 100, best[3], best[4]))
        for g in groups:
            if best[5][g]:
                print("  %-7s %5.1f%% 被判为 AI" % (g, np.mean(np.array(best[5][g]) >= best[4]) * 100))
    else:
        print("\n没有组合能守住误报上限。")


if __name__ == "__main__":
    main()
