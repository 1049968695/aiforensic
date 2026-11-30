# -*- coding: utf-8 -*-
"""
probe_matched.py —— 配对受控实验

上一轮探针有个致命缺陷：真图组是 PNG（未压缩），AI 组是 JPEG（压过），
所以 dqs / blk / rg 这些特征的 AUC=1.000 是"格式差异"而不是"AI 特征"。

这个实验把两边拉到同一条起跑线上：
  对真图 PNG 和 AI PNG **施加完全相同的处理链**，再比较。
  处理链：原样 / q=80 重编码 / q=80 + 短边缩到 1024（模拟社交平台）
  处理完之后两边压缩历史、尺寸、块效应都对齐，剩下的差异才是真信号。
"""

import os
import glob
import random
import shutil
import numpy as np
from PIL import Image

import fsig

random.seed(11)
TMP = "out/_menc"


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


def variant(src, tag):
    """按 tag 施加处理链，返回临时文件路径（已经是最终要分析的那份）。"""
    im = Image.open(src).convert("RGB")
    if tag == "q80":
        out = os.path.join(TMP, "q80_%s.jpg" % abs(hash(src)))
        im.save(out, "JPEG", quality=80)
        return out
    if tag == "q80s":
        w, h = im.size
        s = 1024.0 / min(w, h)
        if s < 1:
            im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
        out = os.path.join(TMP, "q80s_%s.jpg" % abs(hash(src)))
        im.save(out, "JPEG", quality=80)
        return out
    return src


def run(files, tag):
    rows = []
    for i, p in enumerate(files):
        try:
            rows.append(fsig.extract(variant(p, tag)))
        except Exception as e:
            print("  跳过", os.path.basename(p), e)
        if (i + 1) % 40 == 0:
            print("    %d/%d" % (i + 1, len(files)), flush=True)
    return rows


def main():
    if os.path.isdir(TMP):
        shutil.rmtree(TMP)
    os.makedirs(TMP, exist_ok=True)

    real = sorted(glob.glob("vendor/CocoGlide/real/*.png"))
    ai = sorted(glob.glob("vendor/AIArt/*"))
    real = random.sample(real, 100)

    aip, aij = [], []
    for p in ai:
        try:
            if Image.open(p).format == "PNG":
                aip.append(p)
        except Exception:
            pass
    aip = random.sample(aip, 90)

    res = {}
    for tag in ("raw", "q80", "q80s"):
        print("[%s] 真图" % tag, flush=True)
        res[("real", tag)] = run(real, tag)
        print("[%s] AI图" % tag, flush=True)
        res[("ai", tag)] = run(aip, tag)

    print("\n" + "=" * 84)
    print("配对受控：同样处理链下，真图 vs AI 的单特征 AUC")
    print("=" * 84)
    print("%-14s %9s %9s %9s   %s" % ("特征", "原样(未压)", "q80重编码", "q80+缩1024", "结论"))
    table = []
    for k in fsig.KEYS:
        vals = []
        for tag in ("raw", "q80", "q80s"):
            vals.append(auc([r[k] for r in res[("ai", tag)]],
                            [r[k] for r in res[("real", tag)]]))
        # 用"距离 0.5 的最近值"作为稳健判别力（两种方向都要能抗）
        robust = min(abs(v - 0.5) for v in vals) + 0.5
        tag_ = ("稳定" if abs(vals[0] - 0.5) > 0.15 and min(abs(v - 0.5) for v in vals) > 0.10
                else "压缩后失效" if abs(vals[0] - 0.5) > 0.15 else "本无用")
        print("%-14s %9.3f %9.3f %9.3f   %s" % (k, vals[0], vals[1], vals[2], tag_))
        table.append((k, vals[0], vals[1], vals[2], robust))

    print("\n---- 压缩后仍然稳定（按 q80 与 q80s 中较弱的那档排序）")
    survivors = [t for t in table
                 if abs(t[1] - 0.5) > 0.12 and abs(t[2] - 0.5) > 0.10 and abs(t[3] - 0.5) > 0.10
                 and (t[2] - 0.5) * (t[1] - 0.5) > 0]
    for k, a1, a2, a3, rb in sorted(survivors, key=lambda x: -x[4]):
        print("  %-14s raw=%.3f q80=%.3f q80s=%.3f" % (k, a1, a2, a3))
    if not survivors:
        print("  没有。所有特征在统一压缩后都退回到随机水平附近。")

    # 校验：两边的压缩历史是否真的对齐了
    print("\n---- 对齐校验（中位数）")
    for tag in ("raw", "q80", "q80s"):
        for g in ("real", "ai"):
            d = res[(g, tag)]
            print("  %-5s %-3s dqs=%6.2f blk=%.3f noise=%.3f long边≈%s" % (
                tag, g,
                np.median([r["dqs"] for r in d]),
                np.median([r["blk"] for r in d]),
                np.median([r["noise"] for r in d]), "同批"))

    with open("out/probe_matched.csv", "w", encoding="utf-8") as fh:
        fh.write("feature,auc_raw,auc_q80,auc_q80s\n")
        for k, a1, a2, a3, _ in table:
            fh.write("%s,%.4f,%.4f,%.4f\n" % (k, a1, a2, a3))
    print("\n已写 out/probe_matched.csv")


if __name__ == "__main__":
    main()
