# -*- coding: utf-8 -*-
"""
eval_hf.py —— 学习型检测器的外部检验

用和杀死手工模型完全相同的那套测试集，看学习型模型能不能过关：
  aiart  538 张 AI 生成   -> 应该判高
  wx      41 张微信真图   -> 应该判低（手工模型在这里 97.6% 误报）
  phone    9 张手机原图   -> 应该判低（手工模型在这里 100% 误报）
  coco    真图             -> 应该判低
  glide   AI 局部重绘      -> 本来就难，仅作参考

必须用带 transformers 的解释器：
  <带 transformers 的 Python 解释器>，由环境变量 AIFORENSIC_HF_PY 指定，
  默认取本机 WorkBuddy 自带的 envs/default（见 aiforensic/config.py）
"""

import os
import csv
import sys
import glob
import random
import numpy as np

import _bootstrap  # noqa: F401  把仓库根加入 sys.path
from aiforensic.config import AIART, COCOGLIDE, EVAL_SET, RUNS
from aiforensic import hf_detector as hf_ai

random.seed(3)


def auc(pos, neg):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]; neg = neg[np.isfinite(neg)]
    if len(pos) < 3 or len(neg) < 3:
        return float("nan")
    a = np.concatenate([pos, neg])
    r = np.empty(len(a)); r[a.argsort()] = np.arange(1, len(a) + 1)
    _, inv, c = np.unique(a, return_inverse=True, return_counts=True)
    if (c > 1).any():
        s = np.zeros(len(c)); np.add.at(s, inv, r); r = (s / c)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pick(pat, n, seed):
    fs = sorted(glob.glob(pat))
    if n and len(fs) > n:
        fs = random.Random(seed).sample(fs, n)
    return fs


def main():
    jobs = [
        ("aiart", 1, pick(str(AIART / "*"), 150, 1)),
        ("wx",    0, pick(str(EVAL_SET / "real_wx/*"), None, 2)),
        ("phone", 0, pick(str(EVAL_SET / "real_pair/*"), None, 3) +
                      pick(str(EVAL_SET / "real_hd/*"), None, 3)),
        ("coco",  0, pick(str(COCOGLIDE["real"] / "*.png"), 120, 4)),
        ("glide", 1, pick(str(COCOGLIDE["fake"] / "*.png"), 120, 5)),
    ]

    out = {}
    for name in ("ateeqq", "swin"):
        print("\n===== 模型 %s =====" % name, flush=True)
        res = {}
        for group, label, files in jobs:
            ps = []
            for i, p in enumerate(files):
                try:
                    ps.append(hf_ai.score(p, name))
                except Exception as e:
                    print("  跳过 %s: %s" % (os.path.basename(p), str(e)[:60]))
                if (i + 1) % 40 == 0:
                    print("  %s %d/%d" % (group, i + 1, len(files)), flush=True)
            res[group] = (label, ps)
            print("  %-6s %3d 张  中位 %.3f  判AI(>=0.5) %5.1f%%"
                  % (group, len(ps), np.median(ps) if ps else float("nan"),
                     np.mean(np.array(ps) >= 0.5) * 100 if ps else float("nan")),
                  flush=True)
        out[name] = res

    # 汇总
    print("\n" + "=" * 74)
    print("学习型检测器 vs 我们拟合的手工模型")
    print("=" * 74)
    print("%-22s %10s %10s %10s %10s" % ("测试集", "Ateeqq", "Swin", "手工模型", "应有表现"))
    manual = {"aiart": "检出 94.1%", "wx": "误报 97.6%", "phone": "误报 100%",
              "coco": "误报 ~0%", "glide": "检出 7.3%"}
    should = {"aiart": "高", "wx": "低", "phone": "低", "coco": "低", "glide": "偏高"}
    for group, label, _ in jobs:
        vals = []
        for name in ("ateeqq", "swin"):
            ps = np.array(out[name][group][1])
            vals.append((ps >= 0.5).mean() * 100 if len(ps) else float("nan"))
        print("%-22s %9.1f%% %9.1f%% %10s %10s"
              % (group + ("(AI)" if label else "(真)"), vals[0], vals[1],
                 manual[group], should[group]))

    # AUC：AI 组 vs 真图组合
    for name in ("ateeqq", "swin"):
        pos = np.concatenate([np.array(out[name][g][1]) for g, l, _ in jobs if l == 1])
        neg = np.concatenate([np.array(out[name][g][1]) for g, l, _ in jobs if l == 0])
        print("\n%s: AI(x%d) vs 真实照片(x%d)  AUC = %.4f"
              % (name, len(pos), len(neg), auc(pos, neg)))
        for f in (0.01, 0.05, 0.10):
            thr = np.quantile(neg, 1 - f)
            print("   误报 %4.1f%% -> 召回 %5.1f%%  (阈值 %.3f)"
                  % (f * 100, (pos >= thr).mean() * 100, thr))

    with open(RUNS / "eval_hf.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "group", "file", "label", "p_ai"])
        for name in out:
            for group, label, files in jobs:
                for f, p in zip(files, out[name][group][1]):
                    w.writerow([name, group, os.path.basename(f), label, p])
    print("\n已写", RUNS / "eval_hf.csv")


if __name__ == "__main__":
    main()
