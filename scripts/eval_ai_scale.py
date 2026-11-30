# -*- coding: utf-8 -*-
"""
eval_scale.py —— 输入尺度实验

动机：SigLIP 输入是 224x224。手机原图 4000x3000 进模型前被压成 224x224，
等于丢掉 99.7% 的像素。真实照片的颗粒噪声、镜头像差、传感器特征全部消失，
模型只剩下"语义上像不像真照片"这一条线索。

这既解释了它抓 AI 很准（AI 图语义确实塑料），也解释了它为什么冤枉真实照片
（压成缩略图之后同样"干净"）。

这里测几种替代方案，看能不能把细节还回去：
  whole      整图 resize 224（当前基线）
  ms5_mean   整图 + 4 个角的原生方块，5 视图平均
  ms5_max    同上取最大
  grid_mean  原生网格切块（最多 9 块）平均
  grid_p75   同上的 75 分位（比 max 稳，比 mean 敏感）
  blend      整图与 grid_p75 再平均

关键判据不看总准确率，看**固定 5% 误报下的召回**——真实照片被冤枉的代价比漏检高。
"""

import glob
import random
import numpy as np
import torch
from PIL import Image

import _bootstrap  # noqa: F401  把仓库根加入 sys.path
from aiforensic.config import AIART, COCOGLIDE, EVAL_SET, RUNS
from aiforensic import hf_detector as hf_ai

random.seed(5)
GROUPS = [
    ("aiart", 1, 100, str(AIART / "*")),
    ("coco", 0, 80, str(COCOGLIDE["real"] / "*.png")),
    ("wx", 0, None, str(EVAL_SET / "real_wx/*")),
    ("phone", 0, None, str(EVAL_SET / "real_pair/*")),
    ("phone", 0, None, str(EVAL_SET / "real_hd/*")),
]
MAXV = 10          # 单图最多切几个视图，防止大图拖死


def crops(im, side, n_max=MAXV):
    """原生分辨率上切 side×side 的块：中心优先，然后按位置铺开。"""
    W, H = im.size
    side = min(side, W, H)
    xs = [0, W - side, (W - side) // 2]
    ys = [0, H - side, (H - side) // 2]
    pts = [(x, y) for y in ys for x in xs]
    # 中心优先
    pts.sort(key=lambda p: abs(p[0] - (W - side) / 2) + abs(p[1] - (H - side) / 2))
    out = []
    seen = set()
    for x, y in pts:
        if (x, y) in seen:
            continue
        seen.add((x, y))
        out.append(im.crop((x, y, x + side, y + side)))
        if len(out) >= n_max:
            break
    return out


@torch.no_grad()
def p_ai_batch(proc, model, ai_idx, imgs):
    if not imgs:
        return np.array([])
    x = proc(images=imgs, return_tensors="pt")["pixel_values"]
    logits = model(pixel_values=x).logits
    return torch.softmax(logits, dim=-1)[:, ai_idx].numpy()


def score_views(im, name):
    proc, model, ai_idx, _ = hf_ai.load(name)
    W, H = im.size
    out = {}

    whole = p_ai_batch(proc, model, ai_idx, [im])[0]
    out["whole"] = whole

    side5 = min(1024, W, H)
    v5 = p_ai_batch(proc, model, ai_idx, crops(im, side5, 5))
    out["ms5_mean"] = float(v5.mean())
    out["ms5_max"] = float(v5.max())

    sideg = min(512, W, H)
    vg = p_ai_batch(proc, model, ai_idx, crops(im, sideg, MAXV))
    out["grid_mean"] = float(vg.mean())
    out["grid_p75"] = float(np.percentile(vg, 75))

    out["blend"] = float(0.5 * whole + 0.5 * out["grid_p75"])
    return out


def recall_at_fpr(pos, neg, fpr=0.05):
    thr = np.quantile(neg, 1 - fpr)
    return float((np.asarray(pos) >= thr).mean()), float(thr)


def main():
    files = []
    for g, lab, cap, pat in GROUPS:
        fs = sorted(glob.glob(pat))
        if cap and len(fs) > cap:
            fs = random.sample(fs, cap)
        files += [(g, lab, f) for f in fs]
    print("样本 %d 张" % len(files), flush=True)

    rows = []
    for i, (g, lab, f) in enumerate(files):
        try:
            im = Image.open(f).convert("RGB")
        except Exception:
            continue
        rec = {"group": g, "label": lab, "file": f}
        for name in ("ateeqq", "swin"):
            try:
                for k, v in score_views(im, name).items():
                    rec[name + "_" + k] = v
            except Exception as e:
                print("  失败", f, e)
        rows.append(rec)
        if (i + 1) % 20 == 0:
            print("  %d/%d" % (i + 1, len(files)), flush=True)

    groups = sorted({r["group"] for r in rows})
    print("\n" + "=" * 78)
    print("固定 5%% 误报下，各组召回率（AI组=召回，真图组=实际误报）")
    print("=" * 78)
    variants = ["whole", "ms5_mean", "ms5_max", "grid_mean", "grid_p75", "blend"]
    for name in ("ateeqq", "swin"):
        print("\n【%s】" % name)
        print("%-11s %8s %8s %8s %8s %10s" % ("视图", "aiart", "coco", "wx", "phone", "AUC"))
        for v in variants:
            key = name + "_" + v
            pos = [r[key] for r in rows if r["label"] == 1 and key in r]
            neg = [r[key] for r in rows if r["label"] == 0 and key in r]
            if len(pos) < 5 or len(neg) < 5:
                continue
            cells = []
            for g in ("aiart", "coco", "wx", "phone"):
                sub = [r[key] for r in rows if r["group"] == g and key in r]
                cells.append(np.mean(np.array(sub) >= np.quantile(neg, 0.95)) * 100
                             if sub else float("nan"))
            # AUC
            a = np.concatenate([pos, neg])
            rk = np.empty(len(a)); rk[np.argsort(a)] = np.arange(1, len(a) + 1)
            _, inv, c = np.unique(a, return_inverse=True, return_counts=True)
            if (c > 1).any():
                s = np.zeros(len(c)); np.add.at(s, inv, rk); rk = (s / c)[inv]
            pos_a = np.array(pos)
            auc = (rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
            print("%-11s %7.1f%% %7.1f%% %7.1f%% %7.1f%% %10.4f"
                  % (v, cells[0], cells[1], cells[2], cells[3], auc))

    # 两模型融合下再比一次
    print("\n" + "=" * 78)
    print("融合（几何均值）后：固定 5% 误报下的召回")
    print("=" * 78)
    print("%-11s %8s %8s %8s %8s %10s" % ("视图", "aiart", "coco", "wx", "phone", "AUC"))
    for v in variants:
        ka, ks = "ateeqq_" + v, "swin_" + v
        ok = [r for r in rows if ka in r and ks in r]
        for r in ok:
            r["_f"] = (max(r[ka], 1e-6) * max(r[ks], 1e-6)) ** 0.5
        pos = [r["_f"] for r in ok if r["label"] == 1]
        neg = [r["_f"] for r in ok if r["label"] == 0]
        if len(pos) < 5 or len(neg) < 5:
            continue
        thr = np.quantile(neg, 0.95)
        cells = [np.mean(np.array([r["_f"] for r in ok if r["group"] == g]) >= thr) * 100
                 for g in ("aiart", "coco", "wx", "phone")]
        a = np.concatenate([pos, neg])
        rk = np.empty(len(a)); rk[np.argsort(a)] = np.arange(1, len(a) + 1)
        _, inv, c = np.unique(a, return_inverse=True, return_counts=True)
        if (c > 1).any():
            s = np.zeros(len(c)); np.add.at(s, inv, rk); rk = (s / c)[inv]
        pos_a = np.array(pos)
        auc = (rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
        print("%-11s %7.1f%% %7.1f%% %7.1f%% %7.1f%% %10.4f"
              % (v, cells[0], cells[1], cells[2], cells[3], auc))

    import csv as _csv
    if rows:
        with open(RUNS / "eval_scale.csv", "w", newline="", encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\n已写", RUNS / "eval_scale.csv")


if __name__ == "__main__":
    main()
