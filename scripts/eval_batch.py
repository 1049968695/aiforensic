"""批量评测 aiforensic 的判别力。

用法:
    python eval_batch.py [评测根目录] [--no-tf] [--size-limit 1024]

    手机原图（4000×3000）在 CPU 上跑 TruFor 约 28 s/张，100 张就是一个中午。
    --size-limit 1024 能把长边压到 1024 再推理，快 3~4 倍，代价是小面积
    篡改的定位精度会掉。--no-tf 则完全跳过 TruFor，只跑手工特征（几乎瞬时）。

根目录下每个子目录就是一个样本类别，目录名即类名（跳过 mask 和 _ 开头的辅助目录）:

    samples/eval/
        real/           真实照片（CocoGlide，256² PNG，无 EXIF）
        real_daxing/    真实照片（手机直出，带完整 EXIF）  <- daxing_fetch.py 产出
        real_wx/        同一批图经微信普通发送后的版本
        ai/             AI 生成的图
        forge/          被 P 过的图
        mask/           forge 对应的真值掩码，同名 .png，白色=篡改区域

判定口径: 目录名 real* 一律算负类，ai 算 AI 正类，forge 算篡改正类。
想加新数据集不用改代码，建个目录扔进去就行。

子目录里如果有 daxing_fetch.py 生成的 _manifest.csv，会自动读出来，
用于区分「带相机 EXIF」和「不带 EXIF」两组真图的误报率。

输出:
    out/eval.csv         每张图的原始分数
    out/eval_summary.txt 混淆矩阵 + 阈值扫描 + 定位 IoU + 分来源误报 + 微信漂移

设计要点:
    1) 不重复实现评分逻辑，直接调 aiforensic.analyze()，保证评测口径和
       实际出一份报告时完全一致。
    2) analyze() 会顺手把可视化图编码成 base64，这里用完立刻丢掉，
       否则几百张图会把内存吃光。
    3) 定位 IoU 用的是 TruFor 概率图 > 0.5 的二值化结果，和报告里画框
       用的是同一张图。
"""

import os
import sys
import csv
import glob
import time

import numpy as np
import cv2

import _bootstrap  # noqa: F401  把仓库根加入 sys.path
from aiforensic.config import AIART, COCOGLIDE, EVAL_SET, RUNS
from aiforensic import pipeline as AF

# 判定阈值：和报告里的措辞对齐
#   ai  >= 30 -> 存在 AI 生成迹象及以上
#   tp  >= 28 -> 存在编辑痕迹及以上
TH_AI = 30
TH_TP = 28

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def find_mask(path, root):
    """按几个常见位置找 GT 掩码。"""
    stem = os.path.splitext(os.path.basename(path))[0]
    d = os.path.dirname(path)
    cands = [
        os.path.join(root, "mask", stem + ".png"),
        os.path.join(d, "..", "mask", stem + ".png"),
        os.path.join(d, "mask", stem + ".png"),
        os.path.join(d, stem + "_mask.png"),
        os.path.join(d, stem + "_mask.jpg"),
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def load_mask(mp, hw):
    g = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    if g.shape[:2] != tuple(hw):
        g = cv2.resize(g, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return (g > 127).astype(np.uint8)


def iou_score(pred, gt):
    inter = int(np.logical_and(pred, gt).sum())
    uni = int(np.logical_or(pred, gt).sum())
    return (inter / uni) if uni else 0.0


def read_manifest(d):
    """读 daxing_fetch 生成的 _manifest.csv，拿到每张图的原始 EXIF。

    有这个才知道哪些图带完整相机 EXIF —— 后面要单独统计「有 EXIF 的真图」
    和「被剥了 EXIF 的真图」两组的误报率差异。
    """
    mp = os.path.join(d, "_manifest.csv")
    if not os.path.isfile(mp):
        return {}
    out = {}
    try:
        with open(mp, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                out[r.get("file", "")] = r
    except Exception:
        pass
    return out


def discover(root):
    """root 下所有放图的子目录，跳过 mask / _ 开头的辅助目录。"""
    subs = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d) or name.startswith("_") or name == "mask":
            continue
        subs.append(name)
    return subs


def collect(root):
    """返回 [(绝对路径, 子目录名, manifest 行或 None)]。

    子目录名就是样本类别：real / real_wx / real_daxing 都算负类，
    ai 是 AI 正类，forge 是篡改正类。这样加新数据集不用改代码，
    建个目录扔进去就行。
    """
    items = []
    for sub in discover(root):
        d = os.path.join(root, sub)
        man = read_manifest(d)
        for p in sorted(glob.glob(os.path.join(d, "*"))):
            if os.path.splitext(p)[1].lower() in IMG_EXT:
                items.append((p, sub, man.get(os.path.basename(p))))
    return items


def run(root, use_tf=True):
    items = collect(root)
    if not items:
        print("[!] %s 下没找到放图的子目录（real / real_wx / real_daxing / ai / forge）" % root)
        return None

    rows = []
    t0 = time.time()
    for n, (p, sub, man) in enumerate(items, 1):
        name = os.path.relpath(p, root)
        print("[%3d/%3d] %-40s" % (n, len(items), name), end=" ", flush=True)
        try:
            r = AF.analyze(p, use_trufor=use_tf, use_hf=False)
        except Exception as e:
            print("失败: %s" % e)
            continue

        # 立刻取走需要的东西，把重的东西丢掉
        tfmap = r.pop("tfraw", None)
        r.pop("imgs", None)

        miou = ""
        mp = find_mask(p, root)
        if sub == "forge" and mp is not None and tfmap is not None:
            gt = load_mask(mp, tfmap.shape[:2])
            if gt is not None and gt.sum() > 0:
                pred = (tfmap > 0.5).astype(np.uint8)
                miou = round(iou_score(pred, gt), 4)

        tf_s = round(r["tf"]["score"], 4) if r["tf"] else ""
        raw = r.get("raw") or {}
        g = man or {}
        rows.append({
            "file": name,
            "class": sub,
            "size": r["size"],
            "format": r["format"],
            "ai": r["ai"],
            "tp": r["tp"],
            "tf": tf_s,
            "iou": miou,
            "noise": round(raw.get("noise", 0.0), 2) if raw else "",
            "hf": round(raw.get("hf", 0.0), 4) if raw else "",
            "blk": round(raw.get("blk", 0.0), 3) if raw else "",
            "make": g.get("make", ""),
            "model": g.get("model", ""),
            "exif": "有" if (g.get("make") or g.get("model")) else "",
            "v_ai": r["v_ai"],
            "v_tp": r["v_tp"],
        })
        print("AI=%3d 篡改=%3d TruFor=%-6s IoU=%s" % (r["ai"], r["tp"], tf_s, miou or "-"))

    if not rows:
        print("[!] 一张都没跑成功")
        return None

    print("\n总耗时 %.1f s / %d 张，平均 %.1f s/张"
          % (time.time() - t0, len(rows), (time.time() - t0) / len(rows)))

    os.makedirs("out", exist_ok=True)
    write_csv(rows, str(RUNS / "eval.csv"))
    summary = build_summary(rows)
    with open(RUNS / "eval_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary)
    print(summary)
    return rows


def write_csv(rows, path):
    keys = ["file", "class", "size", "format", "ai", "tp", "tf", "iou",
            "noise", "hf", "blk", "exif", "make", "model", "v_ai", "v_tp"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def binary_block(rows, pos_classes, pred_key, th, title):
    """二分类统计。pos_classes 里的是正类。"""
    tp = fp = fn = tn = 0
    for r in rows:
        y = 1 if r["class"] in pos_classes else 0
        p = 1 if (r[pred_key] != "" and float(r[pred_key]) >= th) else 0
        if y and p:
            tp += 1
        elif y and not p:
            fn += 1
        elif (not y) and p:
            fp += 1
        else:
            tn += 1
    tot = tp + fp + fn + tn
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / tot if tot else 0.0
    lines = []
    lines.append("---- %s（阈值 %s >= %s）" % (title, pred_key, th))
    lines.append("  样本 %d 张：正类 %d，负类 %d" % (tot, tp + fn, fp + tn))
    lines.append("                预测正   预测负")
    lines.append("  实际正  %10d %8d   (召回 %d/%d)" % (tp, fn, tp, tp + fn))
    lines.append("  实际负  %10d %8d   (误报 %d/%d)" % (fp, tn, fp, fp + tn))
    lines.append("  准确率 %.3f   精确率 %.3f   召回 %.3f   F1 %.3f"
                 % (acc, prec, rec, f1))
    return "\n".join(lines), dict(acc=acc, prec=prec, rec=rec, f1=f1)


def build_summary(rows):
    out = []
    out.append("=" * 68)
    out.append("评测汇总")
    out.append("=" * 68)

    cls_count = {}
    for r in rows:
        cls_count[r["class"]] = cls_count.get(r["class"], 0) + 1
    out.append("样本构成: " + "  ".join("%s=%d" % (k, v) for k, v in sorted(cls_count.items())))
    out.append("")

    # 负类 = 所有 real 开头的目录（real / real_wx / real_daxing / real_mine ...）
    neg = sorted([c for c in cls_count if c.startswith("real")])
    if "ai" in cls_count and neg:
        blk, _ = binary_block(rows, ("ai",), "ai", TH_AI, "AI 生成判定")
        out.append(blk)
        out.append("")

    # 篡改二分类：forge 为正类
    if "forge" in cls_count:
        blk, _ = binary_block(rows, ("forge",), "tp", TH_TP, "篡改判定")
        out.append(blk)
        out.append("")

    # TruFor 单独看，不依赖 tp 的加权
    if "forge" in cls_count and rows[0]["tf"] != "":
        blk, _ = binary_block(rows, ("forge",), "tf", 0.5, "TruFor 原始分数判定")
        out.append(blk)
        out.append("")

    # 按目录分开看误报 —— 不同来源的真图差别可能很大（CocoGlide 是 256² PNG，
    # Daxing 是 4000×3000 带 EXIF 的 JPEG），混在一起平均会把问题盖住
    if len(neg) >= 2:
        out.append("---- 分来源的误报率（负类 = 不该报的）")
        out.append("  来源                张数    AI误报         篡改误报")
        for c in neg:
            sub = [r for r in rows if r["class"] == c]
            n = len(sub)
            fa = sum(1 for r in sub if int(r["ai"]) >= TH_AI)
            ft = sum(1 for r in sub if int(r["tp"]) >= TH_TP)
            out.append("  %-18s %5d   %3d (%5.1f%%)   %3d (%5.1f%%)"
                       % (c, n, fa, 100 * fa / n, ft, 100 * ft / n))
        out.append("")

    # 有 EXIF 和没 EXIF 的真图分开统计 —— 这是本次加 Daxing 的核心目的
    real_rows = [r for r in rows if r["class"].startswith("real")]
    if real_rows:
        with_e = [r for r in real_rows if r.get("exif") == "有"]
        without = [r for r in real_rows if r.get("exif") != "有"]
        if with_e and without:
            out.append("---- 真图误报：带相机 EXIF vs 不带 EXIF")
            out.append("  分组          张数   AI误报        噪声σ均值   高频比均值")
            for lab, grp in (("带相机EXIF", with_e), ("无EXIF", without)):
                n = len(grp)
                fa = sum(1 for r in grp if int(r["ai"]) >= TH_AI)
                nz = [float(r["noise"]) for r in grp if r.get("noise") not in ("", None)]
                hf = [float(r["hf"]) for r in grp if r.get("hf") not in ("", None)]
                out.append("  %-12s %5d   %3d (%5.1f%%)   %8.2f   %8.4f"
                           % (lab, n, fa, 100 * fa / n,
                              np.mean(nz) if nz else float("nan"),
                              np.mean(hf) if hf else float("nan")))
            out.append("")
            out.append("  为什么要分: 带 EXIF 的图能触发「有相机信息就降 AI 嫌疑」这条规则，")
            out.append("      不带的不触发。两者误报率差多少，直接决定微信剥掉 EXIF 之后有多危险。")
            out.append("")

    # 定位 IoU
    ious = [r["iou"] for r in rows if r["iou"] not in ("", None)]
    if ious:
        ious = [float(x) for x in ious]
        out.append("---- 定位 IoU（TruFor 概率图 > 0.5 vs GT 掩码，%d 张）" % len(ious))
        out.append("  平均 %.4f   中位 %.4f   最小 %.4f   最大 %.4f"
                   % (np.mean(ious), np.median(ious), np.min(ious), np.max(ious)))
        out.append("  参考: 学术论文里 TruFor 在 CASIA/COVER 上 IoU 约 0.4~0.6")
        out.append("")

    # 任何一对 <base> / <base>_wx 都做漂移对比 —— 但必须先确认真的是同一批图。
    # 不同批的图求平均再相减，出来的差值没有任何意义（实测会把 CocoGlide 的
    # 512 张和微信的 41 张混着比，得出「噪声降了 2.9」这种假结论）。
    for wx in [c for c in cls_count if c.endswith("_wx") or c.endswith("_wechat")]:
        base = wx.rsplit("_", 1)[0]
        if base not in cls_count:
            continue

        def stems(c):
            return {os.path.splitext(os.path.basename(r["file"]))[0]
                    for r in rows if r["class"] == c}

        sb, sw = stems(base), stems(wx)
        paired = len(sb & sw)
        if paired < max(3, 0.3 * len(sw)):
            out.append("---- 跳过漂移对比（%s vs %s）" % (base, wx))
            out.append("  两边同名的图只有 %d 张（%s %d 张 / %s %d 张），"
                       "不是同一批图。" % (paired, base, len(sb), wx, len(sw)))
            out.append("  要算压缩漂移，得把原图和它压缩后的版本用同样的文件名分别放进两个目录。")
            out.append("")
            continue

        def avg(c, k, only_paired=False):
            v = []
            for r in rows:
                if r["class"] != c or r[k] in ("", None):
                    continue
                if only_paired and os.path.splitext(os.path.basename(r["file"]))[0] not in (sb & sw):
                    continue
                v.append(float(r[k]))
            return np.mean(v) if v else float("nan")

        out.append("---- 微信压缩造成的指标漂移（%s vs %s，%d 张配对）"
                   % (base, wx, paired))
        out.append("  指标            原图      微信版     变化")
        for k, lab in (("ai", "AI 分"), ("tp", "篡改分"), ("tf", "TruFor"),
                       ("noise", "噪声σ"), ("hf", "高频比"), ("blk", "块效应")):
            a, b = avg(base, k, True), avg(wx, k, True)
            out.append("  %-12s %8.3f %10.3f %+9.3f" % (lab, a, b, b - a))
        out.append("")
        out.append("  注: 微信普通发送会重编码 JPEG 并剥离大部分 EXIF，")
        out.append("      如果能撑住这个退化，说明检测器在真实传播链路上才站得住。")
        out.append("")

    out.append("明细见 %s" % (RUNS / "eval.csv"))
    return "\n".join(out)


def main(argv):
    root = str(EVAL_SET)
    use_tf = True
    size_limit = None
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("--no-tf", "--no-trufor"):
            use_tf = False
        elif a == "--size-limit" and i + 1 < len(argv):
            size_limit = int(argv[i + 1])
            i += 1
        elif not a.startswith("-"):
            root = a
        i += 1

    if not os.path.isdir(root):
        print("[!] 目录不存在: %s" % root)
        print(__doc__)
        return 1

    if size_limit:
        # 手机原图 4000×3000 在 CPU 上跑 TruFor 要约 28s/张，
        # 把长边压到 1024 能快 3~4 倍，代价是小面积篡改的定位精度下降。
        from aiforensic import trufor as trufor_runner
        trufor_runner.SIZE_LIMIT = size_limit
        print("[i] TruFor 推理长边限制 %d px" % size_limit)

    run(root, use_tf)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
